"""
Verify build_stats_example_from_chgcar produces byte-identical stats inputs to the
full pymatgen path (build_training_example_from_chgcar_dual), and is faster.

The lightweight loader skips pymatgen's charge-density grid parse (plus the .lz4
tempfile decompress and the second file read). It must still yield exactly the same
atomic_numbers / total_target / mag_target / has_mag that feed the standardization
statistics, otherwise the stats would silently change.

Run:  .venv/bin/python test_stats_loader.py [data_dir]
"""
from __future__ import annotations

import os
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import sys
import time
from pathlib import Path

import torch

from run_paw_chgcar import (
    build_training_example_from_chgcar_dual,
    build_stats_example_from_chgcar,
)
from paw_stats import find_chgcar_files, _ChannelAccum, CHANNELS


def _accum_serial(files, use_dual):
    """Fold every file into per-channel accumulators serially (no Pool), using
    either the dual (pymatgen) loader or the lightweight one. Accumulators fully
    determine the final stats tables, so equal accumulators => equal tables."""
    acc = {c: _ChannelAccum() for c in CHANNELS}
    for f in files:
        if use_dual:
            b, t = build_training_example_from_chgcar_dual(str(f), target_order="e3nn")
            an = b.atomic_numbers
        else:
            an, t = build_stats_example_from_chgcar(str(f), target_order="e3nn")
        acc["total"].update(t["total_target"], an)
        if bool(t["has_mag"]):
            acc["mag"].update(t["mag_target"], an)
    return acc


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    files = find_chgcar_files(data_dir)
    if not files:
        raise SystemExit(f"No CHGCAR files under {data_dir}")
    print(f"Comparing {len(files)} file(s) in {data_dir}\n")

    t_dual = 0.0
    t_light = 0.0
    n_checked = 0

    for f in files:
        f = str(f)

        t0 = time.perf_counter()
        batch_stub, td = build_training_example_from_chgcar_dual(f, target_order="e3nn")
        t_dual += time.perf_counter() - t0
        an_ref = batch_stub.atomic_numbers

        t0 = time.perf_counter()
        an_new, tl = build_stats_example_from_chgcar(f, target_order="e3nn")
        t_light += time.perf_counter() - t0

        # atomic numbers: exact, same order
        assert torch.equal(an_new, an_ref), (
            f"{f}: atomic_numbers differ\n ref={an_ref.tolist()}\n new={an_new.tolist()}"
        )
        # has_mag flag
        assert bool(tl["has_mag"]) == bool(td["has_mag"]), f"{f}: has_mag differs"
        # total target: bit-identical
        assert torch.equal(tl["total_target"], td["total_target"]), (
            f"{f}: total_target differs (max abs "
            f"{(tl['total_target'] - td['total_target']).abs().max().item():.3e})"
        )
        # mag target: bit-identical when present
        if bool(td["has_mag"]):
            assert torch.equal(tl["mag_target"], td["mag_target"]), (
                f"{f}: mag_target differs (max abs "
                f"{(tl['mag_target'] - td['mag_target']).abs().max().item():.3e})"
            )

        n_checked += 1
        print(f"  OK  {Path(f).name:35s} n_atoms={an_new.numel():4d}  has_mag={bool(tl['has_mag'])}")

    print(f"\nAll {n_checked} file(s) byte-identical between loaders.")
    print(f"  dual  (pymatgen grid parse): {t_dual:.2f}s")
    print(f"  light (header + aug only):   {t_light:.2f}s")
    if t_light > 0:
        print(f"  speedup: {t_dual / t_light:.1f}x")

    # Accumulator-level parity: the actual reduction input for the stats tables.
    print("\nChecking end-to-end accumulator parity (stats tables identity)...")
    a_new = _accum_serial(files, use_dual=False)
    a_ref = _accum_serial(files, use_dual=True)
    for c in CHANNELS:
        n, r = a_new[c], a_ref[c]
        assert n.n_atoms == r.n_atoms, f"[{c}] n_atoms per-Z differ"
        assert n.n_atoms_s == r.n_atoms_s, f"[{c}] n_atoms per-schema differ"
        for z in r.sum_vec:
            assert torch.equal(n.sum_vec[z], r.sum_vec[z]), f"[{c}] sum_vec Z={z} differ"
            assert torch.equal(n.sumsq_vec[z], r.sumsq_vec[z]), f"[{c}] sumsq_vec Z={z} differ"
        for s in r.sum_vec_s:
            assert torch.equal(n.sum_vec_s[s], r.sum_vec_s[s]), f"[{c}] sum_vec_s schema={s} differ"
            assert torch.equal(n.sumsq_vec_s[s], r.sumsq_vec_s[s]), f"[{c}] sumsq_vec_s schema={s} differ"
    print("  accumulators byte-identical -> stats tables are identical.")


if __name__ == "__main__":
    main()
