# paw_moments.py
"""
Spectral moments of the on-site PAW density matrix D_ij, reconstructed from the
predicted/target augmentation-occupancy coefficients.

Why moments and not eigenvalues:
  The eigenvalues of D_ij are the natural-orbital occupation numbers on an atom.
  Atomic on-site matrices are maximally degenerate by symmetry, so backprop
  through torch.linalg.eigh (whose gradient carries 1/(lambda_i - lambda_j)) is a
  NaN factory. The power-sum moments Tr(D^k) are smooth polynomial invariants of
  the matrix entries -- no eigendecomposition, no degeneracy blow-up -- and by
  Newton's identities they carry the same spectral information.

Reconstruction:
  The stored coefficients are the angular (pair, L, M) expansion of the density,
  a Clebsch-Gordan recoupling of D_ij. For a channel pair (i, j) with angular
  momenta (l1, l2) and stored L-block coefficient vector c[L] in R^(2L+1)
  (e3nn real-SH basis), the density-matrix block is

      D[i:m1, j:m2] = sum_L  sum_M  alpha(l1,l2,L)[M] * w3j(l1,l2,L)[m1,m2,M] * c[L][M]
      alpha(l1,l2,L)[M] = 1 / sum_{m1,m2} w3j(l1,l2,L)[m1,m2,M]^2   (M-independent)

  This alpha is the least-squares pseudo-inverse of the projection D -> c (the
  w3j columns over M are orthogonal). It exactly inverts on the same-parity
  subspace that VASP actually stores; the opposite-parity part of off-diagonal
  (i != j) blocks is not stored, so for k >= 2 these are moments of the
  recoverable reconstruction D-hat (a rigorous lower bound on the true moments),
  not exact occupations -- except schema 15 where nothing is missing. Tr(D) (k=1)
  is exact.

  Because each Q_L (paw_basis_transform) is orthogonal within an L-irrep,
  Tr(D-hat^k) is invariant to the Sanvito<->e3nn basis choice, so moments are
  computed directly on the e3nn-order coefficients the pipeline already produces.
"""
from __future__ import annotations

import os
# e3nn (<=0.4.x) torch.load()s cached constants at import; torch>=2.6 defaults
# weights_only=True and rejects them. Match the vendored mace/paw convention so
# this module imports standalone. Set before e3nn.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

import torch
from e3nn import o3

from paw_mace_model import (
    SCHEMA_L_CHANNELS,
    build_sanvito_blocks,
    build_e3nn_slices,
    Z_TO_SCHEMA,
)


@lru_cache(maxsize=None)
def build_reconstruction(schema: int) -> dict:
    """
    Per-schema reconstruction plan (cached, float64 on CPU).

    Returns a dict:
      N_i:        size of the per-atom density matrix (int)
      placements: list of dicts, one per stored (pair, L) block:
        row, col:  slices into the [N_i, N_i] matrix (channel i rows, channel j cols)
        W:         [2l1+1, 2l2+1, 2L+1] = w3j * alpha (the reconstruction operator)
        alpha:     [2L+1] per-M pseudo-inverse scale (for the closed-form Tr(D^2))
        coeff:     slice into the [:schema] e3nn-order coefficient vector
        offdiag:   True if i != j (fill the transpose block too)
    """
    l_channels = SCHEMA_L_CHANNELS[schema]

    # channel offsets into the N_i x N_i matrix
    offsets: List[int] = []
    pos = 0
    for l in l_channels:
        offsets.append(pos)
        pos += 2 * l + 1
    N_i = pos

    blocks = build_sanvito_blocks(l_channels)
    e3_slices = build_e3nn_slices(blocks)

    placements = []
    for b in blocks:
        i, j = b["pair"]
        l1, l2, L = b["l1"], b["l2"], b["L"]

        w3j = o3.wigner_3j(l1, l2, L).to(torch.float64)     # [2l1+1, 2l2+1, 2L+1]
        denom = (w3j ** 2).sum(dim=(0, 1))                  # [2L+1], M-independent
        alpha = torch.where(denom > 0, 1.0 / denom, torch.zeros_like(denom))
        W = w3j * alpha.view(1, 1, -1)

        placements.append(
            {
                "row": slice(offsets[i], offsets[i] + 2 * l1 + 1),
                "col": slice(offsets[j], offsets[j] + 2 * l2 + 1),
                "W": W,
                "alpha": alpha,
                "coeff": e3_slices[(b["pair"], L)],
                "offdiag": (i != j),
            }
        )

    return {"N_i": N_i, "placements": placements, "schema": schema}


def reconstruct_D(
    coeff_padded: torch.Tensor,
    atomic_numbers: torch.Tensor,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """
    coeff_padded:   [n_atoms, 390] physical, e3nn-order coefficients.
    atomic_numbers: [n_atoms]

    Returns {schema: (idx, D)} where idx are the atom rows of that schema and
    D is [n_schema, N_i, N_i] (same dtype/device as coeff_padded). Autograd-safe:
    the matrix is assembled out-of-place so gradients flow back to the coeffs.
    """
    device = coeff_padded.device
    dtype = coeff_padded.dtype

    schemas = [Z_TO_SCHEMA[int(z)] for z in atomic_numbers.tolist()]
    schemas_t = torch.tensor(schemas, device=device)

    out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for schema in sorted(set(schemas)):
        idx = torch.where(schemas_t == schema)[0]
        rec = build_reconstruction(schema)
        N = rec["N_i"]
        n = idx.numel()

        sub = coeff_padded.index_select(0, idx)             # [n, 390]
        D = coeff_padded.new_zeros((n, N, N))

        for p in rec["placements"]:
            W = p["W"].to(device=device, dtype=dtype)
            c = sub[:, p["coeff"]]                          # [n, 2L+1]
            block = torch.einsum("abm,nm->nab", W, c)       # [n, 2l1+1, 2l2+1]

            # Fresh zero buffer + out-of-place add keeps autograd happy (mirrors
            # the in-place-avoidance in MultiSchemaPAWHead._apply_copy_gates).
            contrib = coeff_padded.new_zeros((n, N, N))
            contrib[:, p["row"], p["col"]] = block
            if p["offdiag"]:
                contrib[:, p["col"], p["row"]] = block.transpose(1, 2)
            D = D + contrib

        out[schema] = (idx, D)

    return out


def spectral_moments(D: torch.Tensor, orders: Sequence[int]) -> torch.Tensor:
    """
    D: [n, N, N]. Returns [n, len(orders)] with Tr(D^k) for each k in orders.
    """
    max_k = max(orders)
    powers = {1: D}
    Dk = D
    for k in range(2, max_k + 1):
        Dk = torch.matmul(Dk, D)
        powers[k] = Dk

    cols = [torch.diagonal(powers[k], dim1=1, dim2=2).sum(dim=1) for k in orders]
    return torch.stack(cols, dim=1)


def moments_from_coeffs(
    coeff_padded: torch.Tensor,
    atomic_numbers: torch.Tensor,
    orders: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    coeff_padded:   [n_atoms, 390] physical, e3nn-order coefficients.
    orders:         iterable of moment orders, e.g. (1, 2, 3).

    Returns:
      moments: [n_atoms, len(orders)]  (Tr(D^k) per atom; 0 for unmapped rows)
      valid:   [n_atoms] bool           (rows that were reconstructed)
    """
    orders = list(orders)
    n_atoms = coeff_padded.shape[0]

    moments = coeff_padded.new_zeros((n_atoms, len(orders)))
    valid = torch.zeros(n_atoms, dtype=torch.bool, device=coeff_padded.device)

    for schema, (idx, D) in reconstruct_D(coeff_padded, atomic_numbers).items():
        m = spectral_moments(D, orders)                     # [n_schema, len(orders)]
        moments = moments.index_copy(0, idx, m)             # out-of-place
        valid = valid.index_fill(0, idx, True)

    return moments, valid


def moment_regularization_loss(
    pred_coeff_padded: torch.Tensor,
    target_coeff_padded: torch.Tensor,
    atomic_numbers: torch.Tensor,
    lambda_tr1: float = 0.05,
    lambda_tr2: float = 0.02,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Relative moment-MSE regularizer for physical e3nn-order PAW coefficients.

    Uses Tr(D) and Tr(D^2), where D is the recoverable one-center matrix
    reconstructed from the augmentation coefficients. This avoids eigenvalue
    differentiation while still constraining the occupation spectrum.
    """
    zero = pred_coeff_padded.new_tensor(0.0)

    if lambda_tr1 == 0.0 and lambda_tr2 == 0.0:
        return zero, {
            "moment_tr1_rel_mse": zero,
            "moment_tr2_rel_mse": zero,
        }

    pred_m, pred_valid = moments_from_coeffs(pred_coeff_padded, atomic_numbers, [1, 2])
    target_m, target_valid = moments_from_coeffs(target_coeff_padded, atomic_numbers, [1, 2])
    valid = pred_valid & target_valid

    if not bool(valid.any().detach().cpu()):
        return zero, {
            "moment_tr1_rel_mse": zero,
            "moment_tr2_rel_mse": zero,
        }

    rel = (pred_m[valid] - target_m[valid]) / (target_m[valid].abs() + eps)
    rel_sq = rel.pow(2)

    tr1_rel_mse = rel_sq[:, 0].mean()
    tr2_rel_mse = rel_sq[:, 1].mean()
    loss = lambda_tr1 * tr1_rel_mse + lambda_tr2 * tr2_rel_mse

    return loss, {
        "moment_tr1_rel_mse": tr1_rel_mse,
        "moment_tr2_rel_mse": tr2_rel_mse,
    }


def tr_d2_closed_form(
    coeff_padded: torch.Tensor,
    atomic_numbers: torch.Tensor,
) -> torch.Tensor:
    """
    Verification helper: Tr(D^2) = ||D||_F^2 as a diagonal quadratic form in the
    coefficients, bypassing matrix assembly. Uses the orthogonality of the w3j
    columns (across both M and L): Tr(D^2) = sum_blocks w_ij * sum_M alpha[M] c[M]^2,
    with w_ij = 1 on the diagonal and 2 on off-diagonal blocks.
    """
    n_atoms = coeff_padded.shape[0]
    out = coeff_padded.new_zeros((n_atoms,))
    schemas = [Z_TO_SCHEMA[int(z)] for z in atomic_numbers.tolist()]
    schemas_t = torch.tensor(schemas, device=coeff_padded.device)

    for schema in sorted(set(schemas)):
        idx = torch.where(schemas_t == schema)[0]
        rec = build_reconstruction(schema)
        sub = coeff_padded.index_select(0, idx)
        acc = sub.new_zeros((idx.numel(),))
        for p in rec["placements"]:
            alpha = p["alpha"].to(device=sub.device, dtype=sub.dtype)
            c = sub[:, p["coeff"]]                          # [n, 2L+1]
            w = 2.0 if p["offdiag"] else 1.0
            acc = acc + w * (alpha.view(1, -1) * c * c).sum(dim=1)
        out = out.index_copy(0, idx, acc)

    return out
