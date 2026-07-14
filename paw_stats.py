# paw_stats.py
"""
Per-element, per-irrep-copy standardization statistics for PAW targets.

Replaces the learnable `element_bias` in `paw_mace_model.py`. Instead of the model
adding a per-element intercept (which breaks L>0 equivariance and does not address
scale conditioning), we standardize the *targets* per irrep copy and have the model
predict an equivariant, unit-scale residual. Predictions are de-standardized before
any conversion back to Sanvito/CHGCAR space.

The one equivariance rule (see paw_mace_action_plan.md §0):
  - shift (mean subtraction): ONLY on 0e copies. Force 0 for L>0 (true mean is 0 by
    symmetry; subtracting anything else rotates the target).
  - scale: ONE scalar per irrep copy, shared across all 2L+1 components. Scalar x
    irrep is equivariance-safe (same structure as the existing gate).

Granularity: per atomic number Z (matching element_bias's Embedding(119, .)), with a
schema-pooled fallback for elements with too few training atoms.

Statistics are computed on the TRAIN split only and persisted to `paw_stats.pt` as
the single source of truth used by both the dataset (standardize targets) and the
writeback path (de-standardize predictions).
"""
from __future__ import annotations

import os
# e3nn (<=0.4.x) torch.load()s its cached constants at import; torch>=2.6 defaults
# weights_only=True and rejects them. Match the vendored mace convention so this
# module is usable standalone (not only after `import mace`). Set before torch.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
# One BLAS/OMP thread per process: workers are one-file-per-core, so per-process
# threading would oversubscribe the node. Set before torch/numpy import.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional

import torch

from paw_mace_model import (
    SCHEMA_COPY_SLICES,
    Z_TO_SCHEMA,
)
from run_paw_chgcar import (
    build_training_example_from_chgcar_dual,
    build_stats_example_from_chgcar,
)

MAX_DIM = 390
CHANNELS = ("total", "mag")


def _safe_print(*args, **kwargs):
    """Best-effort logging. On a shared filesystem the SLURM .out handle can go
    stale mid-job (OSError: [Errno 116] Stale file handle); a failed log write must
    never abort a multi-hour computation, so swallow stdout/stderr I/O errors."""
    try:
        print(*args, **kwargs)
    except OSError:
        pass


# ----------------------------
# Accumulator
# ----------------------------

class _ChannelAccum:
    """Streaming component-wise sums, keyed by Z and by schema (pooled fallback)."""

    def __init__(self):
        # per atomic number Z
        self.n_atoms: Dict[int, int] = {}
        self.sum_vec: Dict[int, torch.Tensor] = {}
        self.sumsq_vec: Dict[int, torch.Tensor] = {}
        # per schema (pooled across all Z that share a schema)
        self.n_atoms_s: Dict[int, int] = {}
        self.sum_vec_s: Dict[int, torch.Tensor] = {}
        self.sumsq_vec_s: Dict[int, torch.Tensor] = {}

    def update(self, target: torch.Tensor, atomic_numbers: torch.Tensor):
        """target: [n_atoms, MAX_DIM] (e3nn order, zero-padded). atomic_numbers: [n]."""
        target = target.double()
        sq = target * target
        for z in atomic_numbers.unique().tolist():
            z = int(z)
            rows = atomic_numbers == z
            n = int(rows.sum())
            s = target[rows].sum(dim=0)
            ss = sq[rows].sum(dim=0)

            self.n_atoms[z] = self.n_atoms.get(z, 0) + n
            self.sum_vec[z] = self.sum_vec.get(z, torch.zeros(MAX_DIM, dtype=torch.double)) + s
            self.sumsq_vec[z] = self.sumsq_vec.get(z, torch.zeros(MAX_DIM, dtype=torch.double)) + ss

            schema = Z_TO_SCHEMA[z]
            self.n_atoms_s[schema] = self.n_atoms_s.get(schema, 0) + n
            self.sum_vec_s[schema] = self.sum_vec_s.get(schema, torch.zeros(MAX_DIM, dtype=torch.double)) + s
            self.sumsq_vec_s[schema] = self.sumsq_vec_s.get(schema, torch.zeros(MAX_DIM, dtype=torch.double)) + ss

    def merge_from(self, other: "_ChannelAccum"):
        """Fold another accumulator's partial sums into self (exact addition)."""
        for z, n in other.n_atoms.items():
            self.n_atoms[z] = self.n_atoms.get(z, 0) + n
            self.sum_vec[z] = self.sum_vec.get(z, torch.zeros(MAX_DIM, dtype=torch.double)) + other.sum_vec[z]
            self.sumsq_vec[z] = self.sumsq_vec.get(z, torch.zeros(MAX_DIM, dtype=torch.double)) + other.sumsq_vec[z]
        for schema, n in other.n_atoms_s.items():
            self.n_atoms_s[schema] = self.n_atoms_s.get(schema, 0) + n
            self.sum_vec_s[schema] = self.sum_vec_s.get(schema, torch.zeros(MAX_DIM, dtype=torch.double)) + other.sum_vec_s[schema]
            self.sumsq_vec_s[schema] = self.sumsq_vec_s.get(schema, torch.zeros(MAX_DIM, dtype=torch.double)) + other.sumsq_vec_s[schema]


def _copy_mu_sig(n_atoms: int, sum_vec: torch.Tensor, sumsq_vec: torch.Tensor,
                 sl: slice, L: int, eps: float) -> Optional[tuple]:
    """Per-copy (mu, sig) pooling all 2L+1 components and all atoms. None if no data."""
    width = sl.stop - sl.start
    n = n_atoms * width
    if n == 0:
        return None
    s = float(sum_vec[sl].sum())
    ss = float(sumsq_vec[sl].sum())
    mu = s / n if L == 0 else 0.0
    var = ss / n - mu * mu
    sig = (max(var, eps * eps)) ** 0.5
    return mu, sig


# ----------------------------
# PAWStats
# ----------------------------

class PAWStats:
    """
    Dense per-Z standardization tables, one pair per channel:
      shift[channel] : [119, MAX_DIM]   (0 for L>0 copies and padding)
      scale[channel] : [119, MAX_DIM]   (1 for padding; >0 elsewhere)

    Fallback (per-Z count < min_atoms -> schema-pooled stats) is baked into the
    dense tables, so applying is a plain row gather by atomic number.
    """

    def __init__(self, shift: Dict[str, torch.Tensor], scale: Dict[str, torch.Tensor],
                 meta: Optional[dict] = None):
        self.shift = shift
        self.scale = scale
        self.meta = meta or {}

    # ---- apply ----

    def _rows(self, atomic_numbers: torch.Tensor, channel: str, dtype: torch.dtype):
        # Index the float64 tables on CPU, then cast to the target dtype and move
        # to the target device together. Casting first keeps float64 off devices
        # that don't support it (e.g. Apple MPS).
        idx = atomic_numbers.detach().to("cpu").long()
        shift = self.shift[channel].index_select(0, idx)
        scale = self.scale[channel].index_select(0, idx)
        shift = shift.to(device=atomic_numbers.device, dtype=dtype)
        scale = scale.to(device=atomic_numbers.device, dtype=dtype)
        return shift, scale

    def standardize(self, y: torch.Tensor, atomic_numbers: torch.Tensor, channel: str) -> torch.Tensor:
        shift, scale = self._rows(atomic_numbers, channel, y.dtype)
        return (y - shift) / scale

    def de_standardize(self, y: torch.Tensor, atomic_numbers: torch.Tensor, channel: str) -> torch.Tensor:
        shift, scale = self._rows(atomic_numbers, channel, y.dtype)
        return y * scale + shift

    # ---- persistence ----

    def save(self, path: str):
        torch.save({"shift": self.shift, "scale": self.scale, "meta": self.meta}, path)

    @classmethod
    def load(cls, path: str) -> "PAWStats":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        return cls(blob["shift"], blob["scale"], blob.get("meta", {}))


# ----------------------------
# Build from train files
# ----------------------------

def _init_worker():
    # Pin torch to one thread so one file truly maps to one core (OMP is pinned via
    # the module-level env var, inherited by fork / re-set by spawn on import).
    torch.set_num_threads(1)


def _accum_from(atomic_numbers, targets):
    accum = {c: _ChannelAccum() for c in CHANNELS}
    accum["total"].update(targets["total_target"], atomic_numbers)
    if bool(targets["has_mag"]):
        accum["mag"].update(targets["mag_target"], atomic_numbers)
    return accum


def _process_one(path: str):
    """Worker: read one file, return per-channel partial accumulators (or a skip).

    Loader chain: the fast custom loader first (atomic numbers + augmentation blocks
    only, no grid parse -- byte-identical targets to the default loader, verified in
    test_stats_loader.py). If it fails (e.g. a header layout it can't parse), fall
    back to the robust default pymatgen loader. Only if that also fails do we skip.

    Returns (ok: bool, skip_msg: Optional[str], accum: Optional[dict], fell_back: bool).
    """
    try:
        atomic_numbers, targets = build_stats_example_from_chgcar(str(path), target_order="e3nn")
        return True, None, _accum_from(atomic_numbers, targets), False
    except Exception as e_fast:
        try:
            batch_stub, targets = build_training_example_from_chgcar_dual(str(path), target_order="e3nn")
            return True, None, _accum_from(batch_stub.atomic_numbers, targets), True
        except Exception as e_full:
            return (False,
                    f"{path}: custom loader {type(e_fast).__name__}: {e_fast}; "
                    f"default loader {type(e_full).__name__}: {e_full}",
                    None, False)


def compute_paw_stats(train_files: List[str], min_atoms: int = 50, eps: float = 1e-6,
                      num_workers: Optional[int] = None) -> PAWStats:
    """
    One streaming pass over the TRAIN files. Reads both channels per file via
    build_training_example_from_chgcar_dual (target_order='e3nn'). For 'mag', only
    magnetic structures (has_mag) contribute.

    Files are processed in parallel (one file per worker/core) and their additive
    partial sums are merged in the parent. num_workers defaults to os.cpu_count().
    """
    accum = {c: _ChannelAccum() for c in CHANNELS}

    workers = num_workers or os.cpu_count() or 1
    paths = [str(p) for p in train_files]
    total = len(paths)
    _safe_print(f"  computing stats over {total} files with {workers} worker(s)", flush=True)

    n_ok = 0
    n_skipped = 0
    n_fallback = 0
    t0 = time.perf_counter()
    with Pool(processes=workers, initializer=_init_worker) as pool:
        for i, (ok, skip_msg, part, fell_back) in enumerate(
            pool.imap_unordered(_process_one, paths, chunksize=8), start=1
        ):
            if ok:
                # A missing / unreadable / malformed CHGCAR must not abort the whole
                # pass — the worker returns ok=False (after both loaders failed) and we
                # skip it (there are usually a few in a large split).
                for c in CHANNELS:
                    accum[c].merge_from(part[c])
                n_ok += 1
                if fell_back:
                    n_fallback += 1
            else:
                n_skipped += 1
                _safe_print(f"  [skip] {skip_msg}", file=sys.stderr)
            if i % 500 == 0 or i == total:
                el = time.perf_counter() - t0
                rate = i / el if el > 0 else 0.0
                _safe_print(f"  {i}/{total} files ({el:.0f}s, {rate:.1f} files/s)", flush=True)

    if n_fallback:
        _safe_print(f"  {n_fallback} file(s) used the default pymatgen loader "
                    f"(custom loader failed on them)", file=sys.stderr)
    if n_skipped:
        _safe_print(f"  skipped {n_skipped} unreadable/invalid file(s); used {n_ok}", file=sys.stderr)

    shift = {c: torch.zeros(119, MAX_DIM, dtype=torch.float64) for c in CHANNELS}
    scale = {c: torch.ones(119, MAX_DIM, dtype=torch.float64) for c in CHANNELS}
    used_fallback = {c: [] for c in CHANNELS}

    for c in CHANNELS:
        a = accum[c]
        for z, schema in Z_TO_SCHEMA.items():
            # `z in a.n_atoms` guards min_atoms=0: an absent element is 0 >= 0 but
            # has no accumulated stats, so it must still take the fallback branch.
            per_z = z in a.n_atoms and a.n_atoms[z] >= min_atoms
            if not per_z:
                used_fallback[c].append(z)
            for copy_idx, sl, ir in SCHEMA_COPY_SLICES[schema]:
                if per_z:
                    res = _copy_mu_sig(a.n_atoms[z], a.sum_vec[z], a.sumsq_vec[z], sl, ir.l, eps)
                else:
                    if a.n_atoms_s.get(schema, 0) == 0:
                        res = None  # no data at all -> identity
                    else:
                        res = _copy_mu_sig(a.n_atoms_s[schema], a.sum_vec_s[schema],
                                           a.sumsq_vec_s[schema], sl, ir.l, eps)
                if res is None:
                    continue  # leave identity (shift 0, scale 1)
                mu, sig = res
                shift[c][z, sl] = mu
                scale[c][z, sl] = sig

    meta = {
        "min_atoms": min_atoms,
        "eps": eps,
        "n_train_files": len(train_files),
        "n_files_used": n_ok,
        "n_files_skipped": n_skipped,
        "n_files_loader_fallback": n_fallback,
        "n_atoms_total": {c: sum(accum[c].n_atoms.values()) for c in CHANNELS},
        "used_fallback": used_fallback,
    }
    # Keep the tables in float64 as the single source of truth (tiny: ~0.7 MB).
    # standardize()/de_standardize() cast to the target/model dtype at apply-time.
    return PAWStats(shift=shift, scale=scale, meta=meta)


# ----------------------------
# Module-level helpers (plan signatures)
# ----------------------------

def standardize(y: torch.Tensor, atomic_numbers: torch.Tensor, channel: str, stats: PAWStats) -> torch.Tensor:
    return stats.standardize(y, atomic_numbers, channel)


def de_standardize(y: torch.Tensor, atomic_numbers: torch.Tensor, channel: str, stats: PAWStats) -> torch.Tensor:
    return stats.de_standardize(y, atomic_numbers, channel)


# ----------------------------
# File discovery + CLI
# ----------------------------

def material_id_from_file(path: Path) -> str:
    """mp-12481.chgcar.lz4 -> mp-12481."""
    return path.name.split(".chgcar")[0]


def train_ids_from_split(split_file: str) -> set:
    """Read the 'train' MP-ID list from a datasplits_*.json file."""
    import json
    with open(split_file) as f:
        split = json.load(f)
    return set(split.get("train", []))


def find_chgcar_files(data_dir: str) -> List[Path]:
    d = Path(data_dir)
    files: List[Path] = []
    for pat in ("*.chgcar.lz4", "*.chgcar", "CHGCAR*"):
        files.extend(sorted(d.rglob(pat)))
    # de-dup, preserve order
    seen = set()
    out = []
    for f in files:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def _verify(stats: PAWStats, train_files: List[Path]):
    """Sanity-check the standardized distribution on the same files."""
    from paw_mace_model import SCHEMA_COPY_SLICES  # noqa

    print("\n=== Verifying standardized statistics ===")
    for channel in CHANNELS:
        # accumulate standardized per-copy mean and rms
        acc = _ChannelAccum()
        any_data = False
        for path in train_files:
            try:
                batch_stub, targets = build_training_example_from_chgcar_dual(str(path), target_order="e3nn")
            except Exception:
                continue  # already reported during compute; skip here too
            if channel == "mag" and not bool(targets["has_mag"]):
                continue
            any_data = True
            y = targets[f"{channel}_target"].double()  # verify the definition in double
            z = batch_stub.atomic_numbers
            y_std = stats.standardize(y, z, channel)
            acc.update(y_std, z)
        if not any_data:
            print(f"[{channel}] no data (skipped)")
            continue

        max_abs_mean_0e = 0.0
        max_rms_dev = 0.0
        max_shift_L = 0.0
        min_scale = float("inf")
        # Elements below min_atoms were standardized with schema-pooled stats, so
        # their *per-Z* distribution isn't unit/zero. Only per-Z-standardized
        # elements should be held to the mean~0 / RMS~1 checks below.
        fb = set(stats.meta.get("used_fallback", {}).get(channel, []))
        for z, schema in Z_TO_SCHEMA.items():
            if acc.n_atoms.get(z, 0) == 0 or z in fb:
                continue
            for copy_idx, sl, ir in SCHEMA_COPY_SLICES[schema]:
                res = _copy_mu_sig(acc.n_atoms[z], acc.sum_vec[z], acc.sumsq_vec[z], sl, 0, 0.0)
                if res is None:
                    continue
                mean, _ = res  # here L forced 0 -> mean is real mean of standardized copy
                # rms of standardized values:
                width = sl.stop - sl.start
                n = acc.n_atoms[z] * width
                rms = (float(acc.sumsq_vec[z][sl].sum()) / n) ** 0.5
                # Structural-constant copies get sig floored to eps; standardizing them
                # is meaningless (and float-noise amplified by 1/eps), so exclude from
                # the mean/RMS distribution checks. They de-standardize back to mu.
                floored = stats.scale[channel][z, sl][0].item() <= 10 * stats.meta["eps"]
                if not floored:
                    if ir.l == 0:
                        max_abs_mean_0e = max(max_abs_mean_0e, abs(mean))
                    max_rms_dev = max(max_rms_dev, abs(rms - 1.0))
                max_shift_L = max(max_shift_L, abs(stats.shift[channel][z, sl].max().item()) if ir.l > 0 else 0.0)
                min_scale = min(min_scale, stats.scale[channel][z, sl].min().item())

        print(f"[{channel}] max|mean(0e)|={max_abs_mean_0e:.2e}  "
              f"max|RMS-1|={max_rms_dev:.2e}  max shift(L>0)={max_shift_L:.2e}  "
              f"min scale={min_scale:.2e}")
        assert max_abs_mean_0e < 1e-6, f"0e mean not ~0: {max_abs_mean_0e}"
        assert max_rms_dev < 1e-4, f"RMS not ~1: 1+{max_rms_dev}"
        assert max_shift_L == 0.0, f"L>0 shift not exactly 0: {max_shift_L}"
        assert min_scale > 0.0, f"non-positive scale: {min_scale}"

    # round-trip check
    print("\n=== Round-trip standardize -> de_standardize ===")
    for path in train_files:
        try:
            batch_stub, targets = build_training_example_from_chgcar_dual(str(path), target_order="e3nn")
        except Exception:
            continue
        for channel in CHANNELS:
            if channel == "mag" and not bool(targets["has_mag"]):
                continue
            y = targets[f"{channel}_target"]
            z = batch_stub.atomic_numbers
            back = stats.de_standardize(stats.standardize(y, z, channel), z, channel)
            err = (back - y).abs().max().item()
            assert err < 1e-6, f"round-trip {channel} {path}: {err}"
    print("round-trip max error < 1e-6  OK")
    print("\nAll verification checks passed.")


def main():
    ap = argparse.ArgumentParser(description="Compute PAW target standardization stats.")
    ap.add_argument("--data-dir", type=str, default="data",
                    help="Directory of *.chgcar.lz4 train files (all files treated as train).")
    ap.add_argument("--out", type=str, default="paw_stats.pt")
    ap.add_argument("--min-atoms", type=int, default=50)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--num-workers", type=int, default=None,
                    help="Parallel worker processes (default: os.cpu_count()).")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--split-file", type=str, default=None,
                    help="datasplits_*.json; restrict to its 'train' IDs present in --data-dir.")
    args = ap.parse_args()

    files = find_chgcar_files(args.data_dir)
    if args.split_file:
        train_ids = train_ids_from_split(args.split_file)
        matched = [f for f in files if material_id_from_file(f) in train_ids]
        _safe_print(f"Split '{Path(args.split_file).name}': {len(train_ids)} train IDs, "
                    f"{len(matched)}/{len(files)} present in {args.data_dir}")
        files = matched
    if not files:
        # Distinct exit code (3) means "no files matched" specifically, so the shell
        # wrapper can fall back to all-files only in that case -- and NOT on a crash.
        _safe_print(f"No CHGCAR train files found under {args.data_dir}"
                    + (f" for split {args.split_file}" if args.split_file else ""),
                    file=sys.stderr)
        sys.exit(3)
    _safe_print(f"Using {len(files)} train files")

    split_label = Path(args.split_file).name if args.split_file else args.data_dir
    t_start = time.perf_counter()
    stats = compute_paw_stats(files, min_atoms=args.min_atoms, eps=args.eps,
                              num_workers=args.num_workers)
    elapsed = time.perf_counter() - t_start
    stats.save(args.out)
    mm, ss = divmod(int(elapsed), 60)
    _safe_print(f"Saved stats to {args.out}")
    _safe_print(f"Elapsed for {split_label}: {mm:d}m{ss:02d}s ({elapsed:.1f}s)")
    _safe_print(f"  n_atoms_total: {stats.meta['n_atoms_total']}")
    _safe_print(f"  fallback (total) elements: {len(stats.meta['used_fallback']['total'])}")

    if args.verify:
        _verify(stats, files)


if __name__ == "__main__":
    main()
