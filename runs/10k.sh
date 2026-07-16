#!/bin/bash
#SBATCH --mail-type=ALL
#SBATCH --job-name=train_10k
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100GB
#SBATCH --time=50:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=10k_h200_%j.out
#SBATCH --error=10k_h200_%j.err

module load Python/3.11.3-GCCcore-12.3.0 CUDA/12.1.1 cuDNN/8.9.2.26-CUDA-12.1.1 cuTENSOR/1.7.0.1-CUDA-12.1.1
source .venv/bin/activate

set -u

SPLIT=10k

REPO_ROOT="${REPO_ROOT:-$PWD}"
PY="${PY:-$REPO_ROOT/.venv/bin/python}"
CONFIG="${CONFIG:-$REPO_ROOT/config.yaml}"
SPLIT_DIR="${SPLIT_DIR:-$REPO_ROOT/data_splits}"
STATS_DIR="${STATS_DIR:-$REPO_ROOT/stats}"
RUNS_DIR="${RUNS_DIR:-$REPO_ROOT/paw_mace_runs}"

# e3nn (<=0.4.x) torch.load()s cached constants at import; torch>=2.6 needs this.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# --stats-file loads the precomputed split stats (runs/get_stats.sh writes these).
# Drop the flag to recompute standardization from the split at train time instead.
"$PY" train_paw_mace.py \
    --config "$CONFIG" \
    --split-name "$SPLIT" \
    --split-file "$SPLIT_DIR/datasplits_mpfull2025_${SPLIT}.json" \
    --stats-file "$STATS_DIR/paw_stats_mpfull2025_${SPLIT}.pt" \
    --out-dir "$RUNS_DIR/$SPLIT"
