#!/bin/bash
#SBATCH --mail-type=ALL
#SBATCH --job-name=postprocess_metrics
#SBATCH --partition=xeon24el8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=60GB
#SBATCH --time=50:00:00
# Per-job log names (%j = job id). A fixed filename is reopened/truncated by every
# submission, which yanks the inode out from under a still-running job and makes its
# stdout fd go stale (OSError: [Errno 116] Stale file handle) mid-run.
#SBATCH --output=postprocess_metrics_%j.out
#SBATCH --error=postprocess_metrics_%j.err

module load Python/3.11.3-GCCcore-12.3.0
source .venv/bin/activate

set -u   # safe now that activation is done

REPO_ROOT="${REPO_ROOT:-$PWD}"
PY="${PY:-$REPO_ROOT/.venv/bin/python}"
CONFIG="${CONFIG:-$REPO_ROOT/config.yaml}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/postprocess_metrics}"
# Optional: restrict to a split file's test ids (leave empty to score every npz found).
SPLIT_FILE="${SPLIT_FILE:-}"
# Optional: force channel (total|mag). Empty => inferred from the npz folder/payload.
CHANNEL="${CHANNEL:-}"
# Parallel workers over materials (one CHGCAR parse per worker). Defaults to the SLURM
# allocation (cpus-per-task), or nproc when run outside SLURM.
NUM_WORKERS="${NUM_WORKERS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}"

# ---------------------------------------------------------------------------
# REPLACE THESE PLACEHOLDER PATHS with the real run out_dirs to score. Each entry
# is a completed run's out_dir (or an aug_pred_dir_test_<channel>/ folder directly).
# One output CSV is written per run dir.
# ---------------------------------------------------------------------------
RUN_DIRS=(
  "/home/scratch12/jels/paw_mace_runs/1k/total_mse_g0p01_w32_l2_r12_i2_c2_n45_seed5/aug_pred_dir_test_total"   # 1k
  "/home/scratch12/jels/paw_mace_runs/10k/total_mse_g0p01_w32_l2_r12_i2_c2_n45_seed5/aug_pred_dir_test_total"   # 10k
  "/home/scratch12/jels/paw_mace_runs/50k/total_mse_g0p01_w32_l2_r12_i2_c2_n45_seed5/aug_pred_dir_test_total"   # 50k
  "/home/scratch12/jels/paw_mace_runs/full/total_mse_g0p01_w32_l2_r12_i2_c2_n45_seed5/aug_pred_dir_test_total"   # full
)

# Output name per RUN_DIRS entry (same index/order). The CSV for RUN_DIRS[i] is
# written to $OUT_DIR/test_metrics_${RUN_NAMES[i]}.csv. Must have the same length as
# RUN_DIRS (the run dirs above all end in aug_pred_dir_test_total, so basenames would
# collide -- these explicit names disambiguate).
RUN_NAMES=(
  "V1_1k"
  "V1_10k"
  "V1_50k"
  "V1_full"
)

# e3nn (<=0.4.x) torch.load()s cached constants at import; torch>=2.6 needs this.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# Ground-truth targets are re-loaded from CHGCARs. This is a SLURM CPU job, so ALWAYS
# use the HPC data dir (project.hpc_data_dir), regardless of runtime.use_hpc_paths
# (which keys off GPU availability and would mispick here). Override with DATA_DIR.
# Plain YAML read only -- no torch/mace import needed just to resolve one path.
if [ -z "${DATA_DIR:-}" ]; then
  DATA_DIR="$("$PY" - "$CONFIG" <<'PY'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))["project"]["hpc_data_dir"])
PY
)"
fi

if [ -z "$DATA_DIR" ]; then
  echo "Could not resolve hpc_data_dir from $CONFIG" >&2
  exit 1
fi

CHANNEL_FLAG=""
[ -n "$CHANNEL" ] && CHANNEL_FLAG="--channel $CHANNEL"

SPLIT_FLAG=""
[ -n "$SPLIT_FILE" ] && SPLIT_FLAG="--split-file $SPLIT_FILE"

mkdir -p "$OUT_DIR"

echo "python:    $PY"
echo "config:    $CONFIG"
echo "data dir:  $DATA_DIR"
echo "out dir:   $OUT_DIR"
echo "channel:   ${CHANNEL:-<inferred>}"
echo "split:     ${SPLIT_FILE:-<none>}"
echo "workers:   $NUM_WORKERS"
echo "run dirs:  ${#RUN_DIRS[@]}"
echo

if [ ${#RUN_NAMES[@]} -ne ${#RUN_DIRS[@]} ]; then
  echo "RUN_NAMES (${#RUN_NAMES[@]}) and RUN_DIRS (${#RUN_DIRS[@]}) must have the same length" >&2
  exit 1
fi

n_ok=0
for i in "${!RUN_DIRS[@]}"; do
  run_dir="${RUN_DIRS[$i]}"
  name="${RUN_NAMES[$i]}"

  if [ ! -d "$run_dir" ]; then
    echo "!! not a directory, skipping: $run_dir"
    echo
    continue
  fi

  out="$OUT_DIR/test_metrics_${name}.csv"
  echo "==== run dir: $name ===="
  # The python script fans out over materials internally (--num-workers), one CHGCAR
  # parse + metric evaluation per worker.
  if "$PY" postprocess_test_metrics.py "$run_dir" \
        --data-dir "$DATA_DIR" \
        --num-workers "$NUM_WORKERS" \
        --out-csv "$out" \
        $CHANNEL_FLAG \
        $SPLIT_FLAG; then
    echo "-> wrote $out"
    n_ok=$((n_ok + 1))
  else
    echo "!! $name FAILED (exit $?) -> check the error log"
  fi
  echo
done

echo "Done. Postprocessed $n_ok/${#RUN_DIRS[@]} run dirs into $OUT_DIR"
