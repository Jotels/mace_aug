#!/bin/bash
#SBATCH --mail-type=ALL
#SBATCH --job-name=sweep_1k
#SBATCH --partition=sm3090el8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100GB
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=sweep_%A_%a.out
#SBATCH --error=sweep_%A_%a.err
# One array task per sweep point == one GPU per config. SLURM fans these across
# every free 3090; %4 throttles to 4 concurrent tasks (raise/lower to taste).
#     cd sweep && python gen_configs.py            # (re)generate configs + manifest
#     sbatch --array=0-14%4 submit_sweep.sh        # 15 points (0..14), 4 at a time
# Rerun a single point:  sbatch --array=13 submit_sweep.sh   # e.g. cueq_mul_ir
# Time cueq alone:       sbatch --array=0,13,14 submit_sweep.sh  # e3nn vs both layouts

module load Python/3.11.3-GCCcore-12.3.0 CUDA/12.1.1 cuDNN/8.9.2.26-CUDA-12.1.1 cuTENSOR/1.7.0.1-CUDA-12.1.1
source .venv/bin/activate

set -u

SPLIT=1k

REPO_ROOT="${REPO_ROOT:-$PWD}"
PY="${PY:-$REPO_ROOT/.venv/bin/python}"
SWEEP_DIR="${SWEEP_DIR:-$REPO_ROOT/sweep}"
SPLIT_DIR="${SPLIT_DIR:-$REPO_ROOT/data_splits}"
STATS_DIR="${STATS_DIR:-$REPO_ROOT/stats}"
RUNS_DIR="${RUNS_DIR:-$REPO_ROOT/paw_mace_runs}"

# e3nn (<=0.4.x) torch.load()s cached constants at import; torch>=2.6 needs this.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# Map SLURM_ARRAY_TASK_ID -> the (idx+1)-th manifest line.
MANIFEST="$SWEEP_DIR/manifest.txt"
LINE=$((SLURM_ARRAY_TASK_ID + 1))
CONFIG_REL=$(sed -n "${LINE}p" "$MANIFEST")
if [ -z "$CONFIG_REL" ]; then
    echo "No manifest entry for array index $SLURM_ARRAY_TASK_ID" >&2
    exit 1
fi
CONFIG="$SWEEP_DIR/$CONFIG_REL"
TAG=$(basename "$CONFIG_REL" .yaml)

# Unique out-dir per point: the auto run_name does NOT encode moment lambdas or
# the TP flag, so points differing only in those must not share an out-dir.
OUT_DIR="$RUNS_DIR/sweep_${SPLIT}/$TAG"
mkdir -p "$OUT_DIR"

echo "== sweep point [$SLURM_ARRAY_TASK_ID] $TAG =="
echo "config:  $CONFIG"
echo "out-dir: $OUT_DIR"

"$PY" train_paw_mace.py \
    --config "$CONFIG" \
    --split-name "$SPLIT" \
    --split-file "$SPLIT_DIR/datasplits_mpfull2025_${SPLIT}.json" \
    --stats-file "$STATS_DIR/paw_stats_mpfull2025_${SPLIT}.pt" \
    --out-dir "$OUT_DIR"
