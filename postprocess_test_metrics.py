# postprocess_test_metrics.py
"""
Recompute / extend per-structure test metrics from a completed run's exported
predictions, without re-running training or loading a checkpoint.

A test run writes two kinds of artifacts (see train_paw_mace.py):
  * out_dir/test_per_structure_errors.csv  -- errors only (no preds/targets)
  * out_dir/aug_pred_dir_test_<channel>/<id>_<channel>_aug.npz  -- the predictions
    (aug_sanvito_padded: physical, Sanvito basis) but NO targets.

This script joins each prediction to its ground truth (re-loaded from the original
CHGCAR by material id) and evaluates a small, extensible metric registry, writing a
CSV that matches the shape of test_per_structure_errors.csv. Adding a new metric is
one function + one registry entry -- see METRIC_REGISTRY below.

Everything is computed in PHYSICAL e3nn space, exactly like test_step, so the base
columns reproduce the original CSV. The npz predictions are inverted from Sanvito
back to e3nn (lossless, orthogonal) before evaluation.

Usage:
    python postprocess_test_metrics.py RUN_DIR [RUN_DIR ...] \
        --data-dir ./data \
        [--channel total] \
        [--split-file data_splits/datasplits_mpfull2025_1k.json] \
        [--out-csv PATH]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

# Importing train_paw_mace runs its vendored-mace bootstrap and gives us the file
# indexing / split / metric helpers (no model or checkpoint is constructed here).
from train_paw_mace import (
    build_material_file_index,
    material_id_from_path,
    load_split_json,
    masked_error_stats,                       # noqa: F401 (used by example metric)
    sanvito_component_error_stats_from_e3nn,   # noqa: F401 (used by example metric)
)
from run_paw_chgcar import build_training_example_from_chgcar_dual
from paw_basis_transform import sanvito_to_e3nn_with_basis_padded
from paw_moments import moments_from_coeffs


# ----------------------------
# Small helpers
# ----------------------------

def _round_list(t: torch.Tensor) -> List[float]:
    return [round(float(v), 8) for v in t.detach().cpu().tolist()]


# ----------------------------
# Metric registry
# ----------------------------
# Each metric is a function (pred_e3nn, target_e3nn, mask, atomic_numbers) -> dict
# of {column_name: scalar_or_list}. All tensors are physical, e3nn-order, [n_atoms, 390].
# `mask` is bool [n_atoms, 390] (True on the valid [:schema] prefix per atom).
#
# To add a new metric: write such a function and append (name, columns, fn) to
# METRIC_REGISTRY. List-valued columns are JSON-encoded in the CSV so they round-trip.

def metric_mae_mse(pred, target, mask, atomic_numbers) -> Dict:
    # Same arithmetic as train_paw_mace.py test_step (per-atom = mean over that
    # atom's valid coefficients; total = mean over all valid coefficients).
    maskf = mask.float()
    diff = pred - target
    per_atom_count = maskf.sum(dim=1).clamp_min(1.0)
    atomic_mae = (diff.abs() * maskf).sum(dim=1) / per_atom_count
    atomic_mse = (diff ** 2 * maskf).sum(dim=1) / per_atom_count

    total_count = maskf.sum().clamp_min(1.0)
    total_mae = (diff.abs() * maskf).sum() / total_count
    total_mse = (diff ** 2 * maskf).sum() / total_count

    return {
        "total_mae": round(float(total_mae), 8),
        "atomic_mae": _round_list(atomic_mae),
        "total_mse": round(float(total_mse), 8),
        "atomic_mse": _round_list(atomic_mse),
    }


def metric_moments(pred, target, mask, atomic_numbers) -> Dict:
    # Tr(D) and Tr(D^2) per-atom relative squared error, same definition as the
    # moment regularizer: rel = (pred - target) / (|target| + eps).
    pred_m, _ = moments_from_coeffs(pred, atomic_numbers, [1, 2])
    target_m, _ = moments_from_coeffs(target, atomic_numbers, [1, 2])
    rel_sq = ((pred_m - target_m) / (target_m.abs() + 1e-6)) ** 2  # [n_atoms, 2]

    return {
        "total_tr1_rel_mse": round(float(rel_sq[:, 0].mean()), 8),
        "atomic_tr1_rel_mse": _round_list(rel_sq[:, 0]),
        "total_tr2_rel_mse": round(float(rel_sq[:, 1].mean()), 8),
        "atomic_tr2_rel_mse": _round_list(rel_sq[:, 1]),
    }


# ---- Example new metric (Sanvito/CHGCAR-basis component errors). Uncomment the
# ---- registry line below to enable it; it appends three columns and leaves the
# ---- base columns untouched. Use this as the template for future metrics.
def metric_sanvito_component(pred, target, mask, atomic_numbers) -> Dict:
    stats = sanvito_component_error_stats_from_e3nn(pred, target, mask, atomic_numbers)
    return {
        "sanvito_mae": round(float(stats["mae"]), 8),
        "sanvito_rmse": round(float(stats["rmse"]), 8),
        "sanvito_maxae": round(float(stats["maxae"]), 8),
    }


# (name, [column names in output order], fn)
METRIC_REGISTRY = [
    ("mae_mse", ["total_mae", "atomic_mae", "total_mse", "atomic_mse"], metric_mae_mse),
    ("moments", ["total_tr1_rel_mse", "atomic_tr1_rel_mse",
                 "total_tr2_rel_mse", "atomic_tr2_rel_mse"], metric_moments),
    # ("sanvito", ["sanvito_mae", "sanvito_rmse", "sanvito_maxae"], metric_sanvito_component),
]

BASE_COLUMNS = ["material_id", "n_atoms", "n_coeff", "atomic_numbers"]


def output_fieldnames() -> List[str]:
    cols = list(BASE_COLUMNS)
    for _name, columns, _fn in METRIC_REGISTRY:
        cols.extend(columns)
    return cols


# ----------------------------
# Locating the prediction npz folder
# ----------------------------

def find_npz_dir(run_dir: Path, channel: str | None) -> Path:
    run_dir = Path(run_dir)

    # The run dir may itself be the npz folder.
    if list(run_dir.glob("*_aug.npz")):
        return run_dir

    if channel is not None:
        pref = run_dir / f"aug_pred_dir_test_{channel}"
        if pref.is_dir() and list(pref.glob("*_aug.npz")):
            return pref

    candidates = [p for p in run_dir.glob("aug_pred_dir_test_*") if p.is_dir()]
    if not candidates:
        candidates = [p for p in run_dir.rglob("aug_pred_dir_test_*") if p.is_dir()]

    dirs = [c for c in candidates if list(c.glob("*_aug.npz"))]
    if not dirs:
        raise FileNotFoundError(
            f"No '*_aug.npz' predictions found under {run_dir} "
            f"(looked in aug_pred_dir_test_* subfolders)."
        )
    if len(dirs) > 1:
        print(f"Warning: multiple prediction folders under {run_dir}; using {dirs[0]}. "
              f"Pass --channel to disambiguate.")
    return dirs[0]


# ----------------------------
# Per-material evaluation
# ----------------------------

def load_prediction_npz(npz_path: Path):
    z = np.load(npz_path, allow_pickle=True)
    material_id = str(z["material_id"])
    channel = str(z["channel"])
    atomic_numbers = torch.tensor(np.asarray(z["atomic_numbers"]).astype(np.int64), dtype=torch.long)
    pred_sanvito = torch.tensor(np.asarray(z["aug_sanvito_padded"], dtype=np.float32))
    mask = torch.tensor(np.asarray(z["mask"])).bool()
    return material_id, channel, atomic_numbers, pred_sanvito, mask


def target_for_channel(chgcar_path: str, channel: str):
    _stub, targets = build_training_example_from_chgcar_dual(chgcar_path, target_order="e3nn")
    if channel == "total":
        return targets["total_target"].float(), targets["total_mask"].bool(), True
    if channel == "mag":
        return targets["mag_target"].float(), targets["mag_mask"].bool(), bool(targets["has_mag"])
    raise ValueError(f"channel must be total or mag, got {channel}")


def evaluate_material(npz_path: Path, chgcar_path: str) -> Dict | None:
    material_id, channel, atomic_numbers, pred_sanvito, pred_mask = load_prediction_npz(npz_path)

    # Invert the export's e3nn->Sanvito conversion so metrics live in physical e3nn
    # space (identical to test_step). This is orthogonal / lossless.
    pred_e3nn, pred_mask_e3nn = sanvito_to_e3nn_with_basis_padded(
        pred_sanvito, pred_mask, atomic_numbers
    )

    target_e3nn, target_mask, channel_ok = target_for_channel(chgcar_path, channel)

    if not channel_ok or not bool(target_mask.any()):
        print(f"  skip {material_id}: no valid '{channel}' target (has_mag/empty).")
        return None

    if target_e3nn.shape != pred_e3nn.shape:
        print(f"  skip {material_id}: shape mismatch pred {tuple(pred_e3nn.shape)} "
              f"vs target {tuple(target_e3nn.shape)}.")
        return None

    if int(target_mask.sum()) != int(pred_mask_e3nn.sum()):
        print(f"  warning {material_id}: mask count differs "
              f"(pred {int(pred_mask_e3nn.sum())} vs target {int(target_mask.sum())}); "
              f"using target mask.")

    mask = target_mask  # order-agnostic; equals pred mask for matching structures

    row: Dict = {
        "material_id": material_id,
        "n_atoms": int(atomic_numbers.shape[0]),
        "n_coeff": int(mask.sum()),
        "atomic_numbers": atomic_numbers.detach().cpu().tolist(),
    }
    for _name, _columns, fn in METRIC_REGISTRY:
        row.update(fn(pred_e3nn, target_e3nn, mask, atomic_numbers))
    return row


# ----------------------------
# Per-run-dir driver
# ----------------------------

def _eval_pair(pair: Tuple[str, str]) -> Dict | None:
    # Top-level (picklable) worker for the process pool: one (npz, chgcar) -> row.
    npz_path, chgcar_path = pair
    return evaluate_material(Path(npz_path), chgcar_path)


def process_run_dir(run_dir: Path, data_index: Dict[str, Path],
                    channel: str | None, test_ids: set | None,
                    out_csv: Path | None, num_workers: int = 1) -> Path | None:
    npz_dir = find_npz_dir(run_dir, channel)
    npz_files = sorted(npz_dir.glob("*_aug.npz"))
    print(f"[{run_dir}] {len(npz_files)} predictions in {npz_dir}")

    # Resolve (npz, chgcar) pairs up front so the heavy per-material work (CHGCAR
    # parse + metrics) can fan out across workers.
    pairs: List[Tuple[str, str]] = []
    n_missing = 0
    for npz_path in npz_files:
        # material id from the npz payload (authoritative), fall back to filename.
        try:
            mid = str(np.load(npz_path, allow_pickle=True)["material_id"])
        except Exception:
            mid = material_id_from_path(npz_path)

        if test_ids is not None and mid not in test_ids:
            continue

        chgcar = data_index.get(mid)
        if chgcar is None:
            n_missing += 1
            continue

        pairs.append((str(npz_path), str(chgcar)))

    if n_missing:
        print(f"  {n_missing} predictions had no CHGCAR in the data dir (skipped).")

    rows: List[Dict] = []
    if num_workers > 1 and len(pairs) > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            # map preserves input order; keep non-None rows.
            rows = [r for r in ex.map(_eval_pair, pairs) if r is not None]
    else:
        rows = [r for r in (_eval_pair(p) for p in pairs) if r is not None]

    if not rows:
        print(f"  no rows produced for {run_dir}; nothing written.")
        return None

    if out_csv is None:
        out_csv = Path(run_dir) / "test_per_structure_errors_postprocessed.csv"
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = output_fieldnames()
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                k: json.dumps(v) if isinstance(v, list) else v
                for k, v in row.items()
            })

    print(f"  wrote {len(rows)} rows to {out_csv}")
    return out_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+",
                        help="One or more run out_dirs (or npz prediction folders).")
    parser.add_argument("--data-dir", required=True,
                        help="Directory of CHGCARs to re-load ground-truth targets from.")
    parser.add_argument("--channel", default=None, choices=["total", "mag"],
                        help="Prediction channel; default: inferred from the npz folder/payload.")
    parser.add_argument("--split-file", default=None,
                        help="Optional split JSON; restrict to its 'test' ids.")
    parser.add_argument("--num-workers", type=int, default=1,
                        help="Parallel workers over materials (one CHGCAR parse per "
                             "worker). Default 1 (serial).")
    parser.add_argument("--out-csv", default=None,
                        help="Output CSV path. Default: <run_dir>/test_per_structure_errors_"
                             "postprocessed.csv (per run dir; only valid with a single run dir).")
    args = parser.parse_args()

    if args.out_csv is not None and len(args.run_dirs) > 1:
        parser.error("--out-csv cannot be combined with multiple run dirs.")

    print(f"Indexing CHGCARs in {args.data_dir} ...")
    data_index = build_material_file_index(args.data_dir)

    test_ids = None
    if args.split_file is not None:
        split = load_split_json(args.split_file)
        test_ids = {material_id_from_path(x) for x in split["test"]}
        print(f"Restricting to {len(test_ids)} test ids from {args.split_file}")

    written = []
    for run_dir in args.run_dirs:
        out = process_run_dir(
            Path(run_dir), data_index, args.channel, test_ids,
            Path(args.out_csv) if args.out_csv else None,
            num_workers=max(1, args.num_workers),
        )
        if out is not None:
            written.append(out)

    print(f"Done. Wrote {len(written)} CSV file(s).")


if __name__ == "__main__":
    main()
