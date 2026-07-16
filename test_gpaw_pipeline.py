# test_gpaw_pipeline.py
"""
Correctness checks for the GPAW density-matrix target pipeline: projection math
on synthetic data for all schemas, plus the reader/unpacking/target-build on the
real sample structures. Needs gpaw_setups.json (generate once with
`python paw_gpaw_setups.py introspect --data-dir data/GPAW`).

Run:  python test_gpaw_pipeline.py
"""
from __future__ import annotations

import os
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from pathlib import Path

import numpy as np
import torch
from ase.data import atomic_numbers as ASE_Z

from paw_mace_model import SCHEMA_L_CHANNELS, SCHEMA_IRREPS
from paw_moments import build_reconstruction
from paw_gpaw_setups import canonical_grouping, load_registry, schema_for_l_channels
from paw_gpaw_data import (
    unpack_density,
    project_D_to_e3nn,
    build_projection,
    read_gpaw_dir,
    build_gpaw_targets,
    roundtrip_residual,
)

DATA = Path(__file__).with_name("data") / "GPAW"


def _reconstruct(c: torch.Tensor, schema: int) -> torch.Tensor:
    rec = build_reconstruction(schema)
    D = c.new_zeros((rec["N_i"], rec["N_i"]))
    for p in rec["placements"]:
        W = p["W"].to(dtype=c.dtype)
        block = torch.einsum("abm,m->ab", W, c[p["coeff"]])
        D[p["row"], p["col"]] += block  # multiple L share a block -> accumulate
        if p["offdiag"]:
            D[p["col"], p["row"]] += block.transpose(0, 1)
    return D


def test_projection_inverts_reconstruction():
    """project(reconstruct(c)) == c exactly, for every schema (the adjoint law)."""
    torch.manual_seed(0)
    for schema in SCHEMA_IRREPS:
        c = torch.randn(schema, dtype=torch.float64)
        D = _reconstruct(c, schema)
        c2 = project_D_to_e3nn(D, schema)
        err = (c - c2).abs().max().item()
        # e3nn's cached wigner_3j constants carry ~float32 precision, so the
        # adjoint law holds to ~1e-7, well below the float32 target scale.
        assert err < 1e-6, f"schema {schema}: roundtrip err {err:.2e}"
        # reconstruct is symmetric under the stored (i<=j) filling
        assert torch.allclose(D, D.T, atol=1e-12), f"schema {schema}: D not symmetric"
    print("[ok] projection inverts reconstruction for all schemas (<1e-6)")


def test_unpack_density_halves_offdiagonals():
    ni = 4
    full = np.array([[1.0, 2.0, 3.0, 4.0],
                     [2.0, 5.0, 6.0, 7.0],
                     [3.0, 6.0, 8.0, 9.0],
                     [4.0, 7.0, 9.0, 10.0]])
    # pack_density: diagonal kept, off-diagonals doubled.
    iu = np.triu_indices(ni)
    packed = full.copy()
    packed[np.triu_indices(ni, k=1)] *= 2.0
    D_p = packed[iu]
    back = unpack_density(D_p, ni)
    assert np.allclose(back, full), "unpack_density did not invert pack_density"
    print("[ok] unpack_density halves off-diagonals (pack/unpack roundtrip exact)")


def test_canonical_grouping():
    # O.PBE native order -> l-grouped schema 78
    grouped, perm = canonical_grouping([0, 1, 0, 1, 2])
    assert grouped == [0, 0, 1, 1, 2], grouped
    assert perm == [0, 4, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12], perm
    assert schema_for_l_channels(grouped) == 78
    print("[ok] canonical_grouping: O [0,1,0,1,2] -> [0,0,1,1,2] (schema 78)")


def _real_atom(material: str, symbol: str):
    ex = read_gpaw_dir(DATA / material)
    Z = ASE_Z[symbol]
    a = int(np.where(ex["atomic_numbers"] == Z)[0][0])
    return ex, a, Z


def test_real_atom_psd_and_trace():
    """Unpacked per-spin D is PSD; total trace matches raw packed diagonal."""
    reg = load_registry()
    for material, symbol in [("mp-770799", "O"), ("mp-772017", "Cl")]:
        ex, a, Z = _real_atom(material, symbol)
        D_sii = ex["D_asii"][a]                              # [nspin, ni, ni]
        for s in range(ex["nspin"]):
            evals = np.linalg.eigvalsh(D_sii[s])
            assert evals.min() > -1e-6, (material, symbol, s, evals.min())
        # perm + project + reconstruct: Tr(D) must be exact (diagonal fully stored)
        perm = reg.perm(Z)
        schema = reg.schema(Z)
        D = torch.from_numpy(D_sii[0]).double()
        Dg = D.index_select(0, perm).index_select(1, perm)
        c = project_D_to_e3nn(Dg, schema)
        D_hat = _reconstruct(c, schema)
        tr_err = abs(float(torch.trace(Dg) - torch.trace(D_hat)))
        resid = roundtrip_residual(Dg, schema)
        assert tr_err < 1e-9, (material, symbol, tr_err)
        print(f"[ok] {material} {symbol}: PSD, Tr exact (err {tr_err:.1e}), "
              f"dropped-content residual {resid:.3%}")


def test_end_to_end_target_shapes():
    """build_gpaw_targets produces model-shaped padded targets on a real dir,
    for whichever elements are in the registry (skips dirs with unknown ones)."""
    reg = load_registry()
    ran = 0
    for d in sorted(DATA.iterdir()):
        if not (d / "D_asp.npz.lz4").exists():
            continue
        ex = read_gpaw_dir(d)
        missing = {int(z) for z in ex["atomic_numbers"]} - set(reg.elements())
        if missing:
            print(f"[skip] {d.name}: elements not in registry "
                  f"(re-run paw_gpaw_setups.py introspect)")
            continue
        tgt = build_gpaw_targets(ex["atomic_numbers"], ex["D_asii"], ex["nspin"], reg)
        n = len(ex["atomic_numbers"])
        assert tgt["total"].shape == (n, 390)
        assert tgt["total_mask"].shape == (n, 390)
        assert tgt["has_mag"] == (ex["nspin"] == 2)
        ran += 1
        print(f"[ok] {d.name}: targets {tgt['total'].shape}, "
              f"has_mag={tgt['has_mag']}")
    if ran == 0:
        print("[info] no fully-registered structure found; re-run "
              "paw_gpaw_setups.py introspect. Per-atom checks above validate the math.")


if __name__ == "__main__":
    test_projection_inverts_reconstruction()
    test_unpack_density_halves_offdiagonals()
    test_canonical_grouping()
    test_real_atom_psd_and_trace()
    test_end_to_end_target_shapes()
    print("\nAll GPAW pipeline checks passed.")
