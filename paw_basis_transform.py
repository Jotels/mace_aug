from __future__ import annotations

from functools import lru_cache
from typing import Dict, Tuple

import torch
from e3nn import o3

from paw_mace_model import (
    SCHEMA_L_CHANNELS,
    build_sanvito_blocks,
    build_e3nn_slices,
    Z_TO_SCHEMA,
)


def fibonacci_sphere(n: int, dtype=torch.float64, device="cpu") -> torch.Tensor:
    """
    Deterministic near-uniform points on S^2.
    Shape: [n, 3], columns x,y,z.
    """
    i = torch.arange(n, dtype=dtype, device=device)
    phi = torch.pi * (3.0 - torch.sqrt(torch.tensor(5.0, dtype=dtype, device=device)))

    z = 1.0 - 2.0 * (i + 0.5) / n
    r = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
    theta = phi * i

    x = r * torch.cos(theta)
    y = r * torch.sin(theta)

    return torch.stack([x, y, z], dim=-1)


def sanvito_real_sh(L: int, xyz: torch.Tensor) -> torch.Tensor:
    """
    Sanvito/JL real spherical harmonics in M=-L,...,+L order.

    xyz: [N, 3], assumed unit vectors.
    returns: [N, 2L+1]

    Matches the explicit Cartesian convention in Sanvito's sph_harm code
    for L <= 4. For L > 4, we use e3nn's documented trick:
      e3nn.spherical_harmonics(L, xyz[:, [1,2,0]])
    which matches standard real spherical harmonics in M=-L..L order.
    This is needed for L=5,6 in schema 390.
    """
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]

    pi = torch.pi

    if L == 0:
        sfact = 0.5 * (1.0 / pi) ** 0.5
        return torch.stack([sfact * torch.ones_like(x)], dim=-1)

    if L == 1:
        pfact = (3.0 / (4.0 * pi)) ** 0.5
        return torch.stack(
            [
                pfact * y,
                pfact * z,
                pfact * x,
            ],
            dim=-1,
        )

    if L == 2:
        dfact = 0.5 * (15.0 / pi) ** 0.5
        dfact0 = 0.25 * (5.0 / pi) ** 0.5
        return torch.stack(
            [
                dfact * x * y,
                dfact * y * z,
                dfact0 * (3.0 * z**2 - 1.0),
                dfact * x * z,
                dfact * (x**2 - y**2) / 2.0,
            ],
            dim=-1,
        )

    if L == 3:
        ffact3 = 0.25 * (35.0 / (2.0 * pi)) ** 0.5
        ffact2 = 0.50 * (105.0 / pi) ** 0.5
        ffact1 = 0.25 * (21.0 / (2.0 * pi)) ** 0.5
        ffact0 = 0.25 * (7.0 / pi) ** 0.5
        return torch.stack(
            [
                ffact3 * y * (3.0 * x**2 - y**2),
                ffact2 * y * x * z,
                ffact1 * y * (5.0 * z**2 - 1.0),
                ffact0 * (5.0 * z**3 - 3.0 * z),
                ffact1 * x * (5.0 * z**2 - 1.0),
                ffact2 * (x**2 - y**2) * z / 2.0,
                ffact3 * x * (x**2 - 3.0 * y**2),
            ],
            dim=-1,
        )

    if L == 4:
        gfact4 = 0.75 * (35.0 / pi) ** 0.5
        gfact3 = 0.75 * (35.0 / (2.0 * pi)) ** 0.5
        gfact2 = 0.75 * (5.0 / pi) ** 0.5
        gfact1 = 0.75 * (5.0 / (2.0 * pi)) ** 0.5
        gfact0 = 0.1875 * (1.0 / pi) ** 0.5
        return torch.stack(
            [
                gfact4 * x * y * (x**2 - y**2),
                gfact3 * y * (3.0 * x**2 - y**2) * z,
                gfact2 * x * y * (7.0 * z**2 - 1.0),
                gfact1 * y * (7.0 * z**3 - 3.0 * z),
                gfact0 * (35.0 * z**4 - 30.0 * z**2 + 3.0),
                gfact1 * x * (7.0 * z**3 - 3.0 * z),
                gfact2 * (x**2 - y**2) * (7.0 * z**2 - 1.0) / 2.0,
                gfact3 * x * (x**2 - 3.0 * y**2) * z,
                gfact4
                * (x**2 * (x**2 - 3.0 * y**2) - y**2 * (3.0 * x**2 - y**2))
                / 4.0,
            ],
            dim=-1,
        )

    # Sanvito code you showed only defines up to L=4 for descriptors.
    # For PAW schema 390 we need L=5,6. e3nn documents that standard real
    # harmonics are obtained by calling e3nn with coordinates y,z,x.
    xyz_yzx = xyz[:, [1, 2, 0]]
    return o3.spherical_harmonics(
        L,
        xyz_yzx,
        normalize=True,
        normalization="integral",
    ).to(dtype=xyz.dtype, device=xyz.device)


@lru_cache(None)
def basis_matrix_sanvito_to_e3nn(
    L: int,
    n_points: int = 2000,
) -> torch.Tensor:
    """
    Returns Q_L with shape [2L+1, 2L+1] such that approximately:

        E(x) = S(x) @ Q_L.T

    where:
        S(x) = Sanvito basis values [N, 2L+1]
        E(x) = e3nn basis values    [N, 2L+1]

    For coefficient vectors c such that:
        f(x) = S(x) @ c_S = E(x) @ c_E

    the coefficient transform is:
        c_E = Q_L @ c_S

    because Q_L is orthogonal.
    """
    xyz = fibonacci_sphere(n_points, dtype=torch.float64)

    S = sanvito_real_sh(L, xyz)  # [N, d]
    E = o3.spherical_harmonics(
        L,
        xyz,
        normalize=True,
        normalization="integral",
    ).to(dtype=torch.float64)  # [N, d]

    # Solve S @ A ~= E, so A maps Sanvito basis functions to e3nn basis functions:
    # E = S @ A. Then Q = A.T gives E_components = Q @ S_components.
    A = torch.linalg.lstsq(S, E).solution  # [d, d]
    Q = A.T.contiguous()

    # Orthogonalize slightly by polar/SVD projection to kill numerical noise.
    U, _, Vh = torch.linalg.svd(Q)
    Q = U @ Vh

    return Q


def print_basis_diagnostics(max_L: int = 6):
    for L in range(max_L + 1):
        Q = basis_matrix_sanvito_to_e3nn(L)
        d = 2 * L + 1
        I = torch.eye(d, dtype=Q.dtype)
        orth_err = (Q.T @ Q - I).abs().max().item()

        xyz = fibonacci_sphere(200, dtype=torch.float64)
        S = sanvito_real_sh(L, xyz)
        E = o3.spherical_harmonics(
            L,
            xyz,
            normalize=True,
            normalization="integral",
        ).to(dtype=torch.float64)

        E_pred = S @ Q.T
        fit_err = (E_pred - E).abs().max().item()

        print(f"L={L}: Q shape={tuple(Q.shape)}, orth_err={orth_err:.3e}, basis_fit_err={fit_err:.3e}")
        if L == 1:
            print("Q_L1 =")
            print(Q)


def sanvito_coeff_block_to_e3nn(coeff_san: torch.Tensor, L: int) -> torch.Tensor:
    """
    coeff_san: [..., 2L+1]
    returns coeff_e3nn: [..., 2L+1]
    """
    Q = basis_matrix_sanvito_to_e3nn(L).to(device=coeff_san.device, dtype=coeff_san.dtype)
    return coeff_san @ Q.T


def e3nn_coeff_block_to_sanvito(coeff_e3: torch.Tensor, L: int) -> torch.Tensor:
    """
    coeff_e3: [..., 2L+1]
    returns coeff_san: [..., 2L+1]
    """
    Q = basis_matrix_sanvito_to_e3nn(L).to(device=coeff_e3.device, dtype=coeff_e3.dtype)
    # Since Q is orthogonal, inverse is Q.T.
    return coeff_e3 @ Q


def sanvito_to_e3nn_with_basis_padded(
    y_sanvito: torch.Tensor,
    mask_sanvito: torch.Tensor,
    atomic_numbers: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Converts raw Sanvito/CHGCAR-order coefficients to:
      e3nn grouped order + e3nn real basis.

    Replaces the old pure-permutation sanvito_to_e3nn_padded.
    """
    y_e3nn = torch.zeros_like(y_sanvito)
    mask_e3nn = torch.zeros_like(mask_sanvito)

    for i, z in enumerate(atomic_numbers.tolist()):
        schema = Z_TO_SCHEMA[int(z)]
        blocks = build_sanvito_blocks(SCHEMA_L_CHANNELS[schema])
        e3_slices = build_e3nn_slices(blocks)

        for b in blocks:
            L = b["L"]
            san = b["sanvito_slice"]
            e3 = e3_slices[(b["pair"], L)]

            coeff_san = y_sanvito[i, san]
            coeff_e3 = sanvito_coeff_block_to_e3nn(coeff_san, L)

            y_e3nn[i, e3] = coeff_e3
            mask_e3nn[i, e3] = True

    return y_e3nn, mask_e3nn


def e3nn_to_sanvito_with_basis_padded(
    y_e3nn: torch.Tensor,
    atomic_numbers: torch.Tensor,
) -> torch.Tensor:
    """
    Converts model output from:
      e3nn grouped order + e3nn real basis
    back to:
      Sanvito/CHGCAR-order coefficients + Sanvito real basis.

    Use this before writing augmentation occupancies back to CHGCAR.
    """
    y_sanvito = torch.zeros_like(y_e3nn)

    for i, z in enumerate(atomic_numbers.tolist()):
        schema = Z_TO_SCHEMA[int(z)]
        blocks = build_sanvito_blocks(SCHEMA_L_CHANNELS[schema])
        e3_slices = build_e3nn_slices(blocks)

        for b in blocks:
            L = b["L"]
            san = b["sanvito_slice"]
            e3 = e3_slices[(b["pair"], L)]

            coeff_e3 = y_e3nn[i, e3]
            coeff_san = e3nn_coeff_block_to_sanvito(coeff_e3, L)

            y_sanvito[i, san] = coeff_san

    return y_sanvito


def check_basis_roundtrip_for_schema(schema: int, ntrials: int = 10):
    blocks = build_sanvito_blocks(SCHEMA_L_CHANNELS[schema])
    e3_slices = build_e3nn_slices(blocks)

    for _ in range(ntrials):
        y_san = torch.randn(schema, dtype=torch.float64)
        y_e3 = torch.zeros_like(y_san)

        for b in blocks:
            L = b["L"]
            san = b["sanvito_slice"]
            e3 = e3_slices[(b["pair"], L)]
            y_e3[e3] = sanvito_coeff_block_to_e3nn(y_san[san], L)

        y_san_back = torch.zeros_like(y_san)
        for b in blocks:
            L = b["L"]
            san = b["sanvito_slice"]
            e3 = e3_slices[(b["pair"], L)]
            y_san_back[san] = e3nn_coeff_block_to_sanvito(y_e3[e3], L)

        err = (y_san_back - y_san).abs().max().item()
        assert err < 1e-10, (schema, err)

    print(f"[PASS] schema {schema}: basis-aware Sanvito <-> e3nn coefficient roundtrip")


if __name__ == "__main__":
    print_basis_diagnostics(max_L=6)
    for schema in [15, 33, 78, 138, 390]:
        check_basis_roundtrip_for_schema(schema)