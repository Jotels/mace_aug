#!/usr/bin/env python3
"""
Generate the hyperparameter-sweep configs from base_24gb.yaml.

Design: OFAT (one factor at a time) around the baseline, plus a few crossed
interaction points. 1 seed. See the README block at the bottom for the rationale.

Each point is a full copy of the base config with only the swept keys overridden,
written to sweep/configs/NN_<tag>.yaml, and its path appended to sweep/manifest.txt
(indexed by SLURM_ARRAY_TASK_ID). The <tag> disambiguates output dirs, which
matters because the auto run_name does NOT encode the moment lambdas or the TP
flag -- two points differing only in those would otherwise collide.
"""
import copy
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
BASE = HERE / "base_24gb.yaml"
OUT_DIR = HERE / "configs"
MANIFEST = HERE / "manifest.txt"

# --- avg_num_neighbors on the r_max axis -------------------------------------
# avg_num_neighbors is a single fixed scalar that divides each atom's summed
# neighbor-messages (mace/modules/blocks.py). It must approximate the dataset's
# TRUE mean neighbor count at the given r_max, otherwise the message-passing stack
# is mis-scaled and the r_max effect gets confounded with a normalization artifact.
#
# The MEASURED values come from neighbor_stats.py (run runs/get_neighbor_stats.sh),
# which builds the exact same neighbor list as collate_mace_graphs at each r_max
# over the split's train files and averages the per-atom counts -- identical to
# mace.modules.utils.compute_avg_num_neighbors, but reading only the CHGCAR header
# so it takes minutes, not hours. They are keyed by r_max in
# stats/neighbor_stats_<split>.json.
#
# If that file is missing we fall back to a crude uniform-density estimate
# (neighbors ~ r^3, anchored so r_max=12 -> 45) and print a warning: real crystals
# are not uniform-density (coordination shells), so the estimate can be off by a
# large factor. Prefer the measured file.
_SPLIT = "mpfull2025_1k"   # base_24gb.yaml trains on the 1k split
_NEIGH_STATS_FILE = REPO_ROOT / "stats" / f"neighbor_stats_{_SPLIT}.json"
_NEIGH_K = 45.0 / (12.0 ** 3)


def _load_measured_neighbors() -> dict | None:
    """{r_max(float): avg(float)} from the precomputed stats, or None if absent."""
    if not _NEIGH_STATS_FILE.exists():
        return None
    blob = json.loads(_NEIGH_STATS_FILE.read_text())
    return {float(k): float(v) for k, v in blob["avg_num_neighbors"].items()
            if v is not None}


_MEASURED_NEIGHBORS = _load_measured_neighbors()
if _MEASURED_NEIGHBORS is None:
    print(f"WARNING: {_NEIGH_STATS_FILE} not found -- falling back to the crude "
          f"r^3 avg_num_neighbors estimate. Run runs/get_neighbor_stats.sh for "
          f"measured values.")


def avg_neighbors_for(r_max: float) -> float:
    if _MEASURED_NEIGHBORS is not None:
        try:
            return round(_MEASURED_NEIGHBORS[float(r_max)], 1)
        except KeyError:
            print(f"WARNING: r_max={r_max} not in {_NEIGH_STATS_FILE.name}; "
                  f"using the r^3 estimate for this point.")
    return round(_NEIGH_K * (r_max ** 3), 1)


def load_base() -> dict:
    with open(BASE) as f:
        return yaml.safe_load(f)


def override(base: dict, model=None, loss=None) -> dict:
    """Deep-copy base and apply model/loss key overrides."""
    cfg = copy.deepcopy(base)
    if model:
        cfg["model"].update(model)
    if loss:
        cfg["loss"].update(loss)
    return cfg


# ---------------------------------------------------------------------------
# Sweep definition. Each entry is (tag, model_overrides, loss_overrides).
# Baseline = base_24gb.yaml unchanged: w32 l3 r12, TP head, moment 0.05/0.02.
# ---------------------------------------------------------------------------
MOMENT_OFF = {"moment_reg_enabled": False, "moment_lambda_tr1": 0.0, "moment_lambda_tr2": 0.0}
MOMENT_STRONG = {"moment_lambda_tr1": 0.10, "moment_lambda_tr2": 0.05}
MOMENT_TR1ONLY = {"moment_lambda_tr1": 0.05, "moment_lambda_tr2": 0.0}

# Guardrail for the fair TP comparison: linear head needs L=6 in the hidden
# irreps (max_ell=6), which is expensive -> drop width to 16 to fit 24 GB.
LINEAR_L6 = {"max_ell": 6, "hidden_width": 16, "use_tensor_product_for_high_L": False}
# Width-matched TP control so the head effect can be separated from width.
TP_L3_W16 = {"hidden_width": 16}

POINTS = [
    # --- shared baseline ---
    ("baseline",        None,                                          None),

    # --- Axis 1: eigenvalue/moment loss (model = baseline) ---
    ("moment_off",      None,                                          MOMENT_OFF),
    ("moment_strong",   None,                                          MOMENT_STRONG),
    ("moment_tr1only",  None,                                          MOMENT_TR1ONLY),

    # --- Axis 2: cutoff radius (loss = baseline; avg_num_neighbors ~ r^3) ---
    ("r4",  {"r_max": 4.0,  "avg_num_neighbors": avg_neighbors_for(4.0)},  None),
    ("r6",  {"r_max": 6.0,  "avg_num_neighbors": avg_neighbors_for(6.0)},  None),
    ("r8",  {"r_max": 8.0,  "avg_num_neighbors": avg_neighbors_for(8.0)},  None),
    ("r10", {"r_max": 10.0, "avg_num_neighbors": avg_neighbors_for(10.0)}, None),
    # r12 == baseline

    # --- Axis 3: tensor products (fair comparison, guarded) ---
    ("tp_l3_w16",   TP_L3_W16,  None),   # width-matched TP control
    ("linear_l6",   LINEAR_L6,  None),   # linear head reaching L=6 via max_ell=6

    # --- A few interactions ---
    ("r6_moment_off",     {"r_max": 6.0, "avg_num_neighbors": avg_neighbors_for(6.0)}, MOMENT_OFF),
    ("r8_moment_off",     {"r_max": 8.0, "avg_num_neighbors": avg_neighbors_for(8.0)}, MOMENT_OFF),
    ("linear_l6_moment_off", LINEAR_L6, MOMENT_OFF),

    # --- Axis 4: cuequivariance backend (baseline arch; 00_baseline is the
    # pure-e3nn timing reference). Only the backend differs, so wall-clock/step
    # time is directly comparable across baseline vs the two layouts. ---
    ("cueq_mul_ir", {"enable_cueq": True, "cueq_layout": "mul_ir"}, None),
    ("cueq_ir_mul", {"enable_cueq": True, "cueq_layout": "ir_mul"}, None),
]


def main():
    base = load_base()
    OUT_DIR.mkdir(exist_ok=True)
    # Clear any stale configs so re-running is idempotent.
    for old in OUT_DIR.glob("*.yaml"):
        old.unlink()

    manifest_lines = []
    for i, (tag, model_ov, loss_ov) in enumerate(POINTS):
        cfg = override(base, model_ov, loss_ov)
        # The auto run_name does not encode moment lambdas or the TP flag, so
        # several points would share a wandb name. Pin the wandb run name to the
        # unique tag so every sweep point is distinguishable in the UI.
        cfg["wandb"]["name"] = f"{i:02d}_{tag}"
        fname = f"{i:02d}_{tag}.yaml"
        path = OUT_DIR / fname
        with open(path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        manifest_lines.append(f"configs/{fname}")
        print(f"[{i:2d}] {tag:22s} -> {fname}")

    with open(MANIFEST, "w") as f:
        f.write("\n".join(manifest_lines) + "\n")

    print(f"\nWrote {len(POINTS)} configs to {OUT_DIR}")
    print(f"Manifest: {MANIFEST}  (submit with --array=0-{len(POINTS) - 1})")


if __name__ == "__main__":
    main()
