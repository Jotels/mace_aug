#!/usr/bin/env python3
"""
debug_irrep_ordering.py

Tests for PAW augmentation irrep/order assumptions.

Run from:
    cd /Users/jels/Desktop/mace_aug
    source .venv/bin/activate
    python debug_irrep_ordering.py

Optional:
    python debug_irrep_ordering.py --schemas 33 138 390
    python debug_irrep_ordering.py --seed 0 --ntrials 20
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

import torch
from e3nn import o3

from paw_mace_model import (
    SCHEMA_L_CHANNELS,
    SCHEMA_IRREPS,
    PERMS,
    build_sanvito_blocks,
    build_e3nn_slices,
)


def random_rotation_matrix(dtype=torch.float64, device="cpu") -> torch.Tensor:
    """
    Generate a random proper rotation matrix using a random unit quaternion.
    """
    q = torch.randn(4, dtype=dtype, device=device)
    q = q / q.norm()

    w, x, y, z = q

    R = torch.tensor(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=dtype,
        device=device,
    )

    return R


def get_block_label(block: Dict) -> str:
    pair = block["pair"]
    l1 = block["l1"]
    l2 = block["l2"]
    L = block["L"]
    san = block["sanvito_slice"]
    M = block["M"]

    return (
        f"sanvito[{san.start:3d}:{san.stop:3d}] "
        f"pair={pair}, l=({l1},{l2}), L={L}, "
        f"M={M[0]}..{M[-1]}"
    )


def print_schema_summary(schema: int) -> None:
    l_channels = SCHEMA_L_CHANNELS[schema]
    blocks = build_sanvito_blocks(l_channels)
    e3_slices = build_e3nn_slices(blocks)

    print("=" * 100)
    print(f"SCHEMA {schema}")
    print(f"  l_channels: {l_channels}")
    print(f"  e3nn irreps: {SCHEMA_IRREPS[schema]}")
    print(f"  e3nn dim: {o3.Irreps(SCHEMA_IRREPS[schema]).dim}")
    print(f"  n Sanvito blocks: {len(blocks)}")
    print()

    print("Sanvito / CHGCAR-assumed block order:")
    for k, b in enumerate(blocks):
        key = (b["pair"], b["L"])
        e3 = e3_slices[key]
        print(
            f"  block {k:3d}: "
            f"{get_block_label(b)}  ->  "
            f"e3nn[{e3.start:3d}:{e3.stop:3d}]"
        )

    print()
    print("e3nn grouped order:")
    for L in sorted({b["L"] for b in blocks}):
        print(f"  L={L}")
        for b in [bb for bb in blocks if bb["L"] == L]:
            key = (b["pair"], b["L"])
            e3 = e3_slices[key]
            san = b["sanvito_slice"]
            print(
                f"    e3nn[{e3.start:3d}:{e3.stop:3d}] "
                f"<- sanvito[{san.start:3d}:{san.stop:3d}], "
                f"pair={b['pair']}, l=({b['l1']},{b['l2']}), M={b['M']}"
            )

    print()


def check_permutation_roundtrip(schema: int, ntrials: int = 10, atol: float = 0.0) -> None:
    e3nn_to_sanvito, sanvito_to_e3nn = PERMS[schema]

    assert e3nn_to_sanvito.shape == (schema,)
    assert sanvito_to_e3nn.shape == (schema,)

    # Check these really are permutations.
    expected = torch.arange(schema)
    assert torch.equal(torch.sort(e3nn_to_sanvito).values, expected)
    assert torch.equal(torch.sort(sanvito_to_e3nn).values, expected)

    max_err_e3 = 0.0
    max_err_san = 0.0

    for _ in range(ntrials):
        x_e3 = torch.randn(schema, dtype=torch.float64)
        x_san = torch.randn(schema, dtype=torch.float64)

        # According to your code:
        #   y_sanvito = y_e3nn[e3nn_to_sanvito]
        #   y_e3nn    = y_sanvito[sanvito_to_e3nn]
        x_san_from_e3 = x_e3[e3nn_to_sanvito]
        x_e3_roundtrip = x_san_from_e3[sanvito_to_e3nn]

        x_e3_from_san = x_san[sanvito_to_e3nn]
        x_san_roundtrip = x_e3_from_san[e3nn_to_sanvito]

        err_e3 = (x_e3_roundtrip - x_e3).abs().max().item()
        err_san = (x_san_roundtrip - x_san).abs().max().item()

        max_err_e3 = max(max_err_e3, err_e3)
        max_err_san = max(max_err_san, err_san)

        assert torch.allclose(x_e3_roundtrip, x_e3, atol=atol, rtol=0.0)
        assert torch.allclose(x_san_roundtrip, x_san, atol=atol, rtol=0.0)

    print(f"[PASS] schema {schema}: permutation roundtrip")
    print(f"       max e3nn -> sanvito -> e3nn error: {max_err_e3:.3e}")
    print(f"       max sanvito -> e3nn -> sanvito error: {max_err_san:.3e}")


def check_synthetic_equivariance(schema: int, ntrials: int = 10, atol: float = 1e-10) -> None:
    """
    Tests that the permutation itself does not break e3nn equivariance.

    We:
      1. sample x_e3 in e3nn grouped order
      2. rotate it using D_from_matrix(R)
      3. permute both x and rotated x to Sanvito order
      4. convert back to e3nn
      5. verify the rotated e3nn vector is unchanged by roundtrip

    This proves:
      e3nn grouped representation + our permutation are algebraically coherent.

    This does NOT prove:
      VASP/Sanvito's real harmonic basis equals e3nn's real harmonic basis.
    """
    irreps = o3.Irreps(SCHEMA_IRREPS[schema])
    e3nn_to_sanvito, sanvito_to_e3nn = PERMS[schema]

    max_roundtrip_err = 0.0
    max_equivariance_err = 0.0
    max_D_orth_err = 0.0

    for _ in range(ntrials):
        R = random_rotation_matrix(dtype=torch.float64)
        D = irreps.D_from_matrix(R).to(dtype=torch.float64)

        x_e3 = torch.randn(schema, dtype=torch.float64)

        # Rotate in e3nn basis.
        y_e3_rot = D @ x_e3

        # Store both original and rotated in Sanvito order.
        x_san = x_e3[e3nn_to_sanvito]
        y_san_rot = y_e3_rot[e3nn_to_sanvito]

        # Convert back to e3nn order.
        x_e3_back = x_san[sanvito_to_e3nn]
        y_e3_rot_back = y_san_rot[sanvito_to_e3nn]

        # Check roundtrip.
        roundtrip_err = max(
            (x_e3_back - x_e3).abs().max().item(),
            (y_e3_rot_back - y_e3_rot).abs().max().item(),
        )

        # Check the same rotation relation after Sanvito roundtrip.
        equivariance_err = (y_e3_rot_back - D @ x_e3_back).abs().max().item()

        # D should be orthogonal for a proper rotation in this real basis.
        I = torch.eye(schema, dtype=torch.float64)
        D_orth_err = (D.T @ D - I).abs().max().item()

        max_roundtrip_err = max(max_roundtrip_err, roundtrip_err)
        max_equivariance_err = max(max_equivariance_err, equivariance_err)
        max_D_orth_err = max(max_D_orth_err, D_orth_err)

        assert roundtrip_err < atol, (schema, roundtrip_err)
        assert equivariance_err < atol, (schema, equivariance_err)

    print(f"[PASS] schema {schema}: synthetic e3nn equivariance survives permutation")
    print(f"       max permutation roundtrip error: {max_roundtrip_err:.3e}")
    print(f"       max equivariance error:          {max_equivariance_err:.3e}")
    print(f"       max D orthogonality error:       {max_D_orth_err:.3e}")


def check_l_block_counts(schema: int) -> None:
    """
    Checks that the multiplicities implied by Sanvito block construction match
    SCHEMA_IRREPS.
    """
    blocks = build_sanvito_blocks(SCHEMA_L_CHANNELS[schema])

    counts = {}
    for b in blocks:
        L = b["L"]
        counts[L] = counts.get(L, 0) + 1

    irreps = o3.Irreps(SCHEMA_IRREPS[schema])
    irrep_counts = {}
    for mul, ir in irreps:
        irrep_counts[ir.l] = irrep_counts.get(ir.l, 0) + mul

    assert counts == irrep_counts, (schema, counts, irrep_counts)

    dim_from_blocks = sum(counts[L] * (2 * L + 1) for L in counts)
    assert dim_from_blocks == schema

    print(f"[PASS] schema {schema}: L-block multiplicities match SCHEMA_IRREPS")
    print(f"       block counts by L: {counts}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--schemas",
        type=int,
        nargs="+",
        default=[33, 138, 390],
        help="Schemas to test.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ntrials", type=int, default=20)
    parser.add_argument(
        "--no-block-print",
        action="store_true",
        help="Do not print full block attribution tables.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    print("Testing PAW irrep/order assumptions")
    print(f"schemas: {args.schemas}")
    print(f"seed: {args.seed}")
    print(f"ntrials: {args.ntrials}")
    print()

    for schema in args.schemas:
        if schema not in SCHEMA_L_CHANNELS:
            raise ValueError(f"Unknown schema {schema}. Known: {sorted(SCHEMA_L_CHANNELS)}")

        if not args.no_block_print:
            print_schema_summary(schema)

        check_l_block_counts(schema)
        check_permutation_roundtrip(schema, ntrials=args.ntrials)
        check_synthetic_equivariance(schema, ntrials=args.ntrials)
        print()

    print("=" * 100)
    print("All internal tests passed.")
    print()
    print("Important interpretation:")
    print("  These tests prove that your declared schema irreps and your permutation")
    print("  are internally coherent in e3nn's basis.")
    print()
    print("  They do NOT prove that VASP/Sanvito uses the same real spherical harmonic")
    print("  basis, M ordering, or sign convention as e3nn.")
    print()
    print("  If learning remains strange, the next test should compare your block order")
    print("  directly against Sanvito's y_data construction or a known PAW block from")
    print("  a hand-constructed simple system.")


if __name__ == "__main__":
    main()