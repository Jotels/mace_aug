#!/bin/bash
#SBATCH --mail-type=ALL
#SBATCH --job-name=check_data
#SBATCH --partition=xeon24el8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=60GB
#SBATCH --time=50:00:00
# Per-job log names (%j = job id). A fixed filename is reopened/truncated by every
# submission, which yanks the inode out from under a still-running job and makes its
# stdout fd go stale (OSError: [Errno 116] Stale file handle) mid-run.
#SBATCH --output=get_stats_%j.out
#SBATCH --error=get_stats_%j.err

module load Python/3.11.3-GCCcore-12.3.0
source .venv/bin/activate

set -u   # safe now that activation is done

REPO_ROOT="${REPO_ROOT:-$PWD}"
PY="${PY:-$REPO_ROOT/.venv/bin/python}"
CONFIG="${CONFIG:-$REPO_ROOT/config.yaml}"
SPLIT_DIR="${SPLIT_DIR:-$REPO_ROOT/data_splits}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/stats}"
MIN_ATOMS="${MIN_ATOMS:-0}"
# Parallel workers per split. Defaults to the SLURM allocation (cpus-per-task), or
# nproc when run outside SLURM. One file is processed per worker/core.
NUM_WORKERS="${NUM_WORKERS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}"

# e3nn (<=0.4.x) torch.load()s cached constants at import; torch>=2.6 needs this.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# This is a SLURM job -- it always runs on the cluster, so ALWAYS use the HPC data
# dir (project.hpc_data_dir), regardless of runtime.use_hpc_paths (which keys off
# GPU availability and would mispick on this CPU partition). Override with DATA_DIR.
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

VERIFY_FLAG=""
[ "${VERIFY:-0}" = "1" ] && VERIFY_FLAG="--verify"

mkdir -p "$OUT_DIR"

# Optional positional args pick which split(s) to run (e.g. `get_stats.sh full` or
# `get_stats.sh full 50k`). Matches either the short name (full) or the full split
# name (mpfull2025_full). No args -> run all splits.
WANT_SPLITS=("$@")

echo "python:    $PY"
echo "config:    $CONFIG"
echo "data dir:  $DATA_DIR"
echo "splits:    $SPLIT_DIR"
echo "out dir:   $OUT_DIR"
echo "min atoms: $MIN_ATOMS"
echo "workers:   $NUM_WORKERS"
if [ ${#WANT_SPLITS[@]} -gt 0 ]; then
  echo "selected:  ${WANT_SPLITS[*]}"
fi
echo

shopt -s nullglob
splits=("$SPLIT_DIR"/datasplits_*.json)
if [ ${#splits[@]} -eq 0 ]; then
  echo "No split files (datasplits_*.json) found in $SPLIT_DIR" >&2
  exit 1
fi

n_ok=0
for split in "${splits[@]}"; do
  name="$(basename "$split" .json)"
  name="${name#datasplits_}"          # e.g. mpfull2025_1k
  short="${name#mpfull2025_}"         # e.g. 1k / full

  # If specific split(s) were requested, skip everything that doesn't match.
  if [ ${#WANT_SPLITS[@]} -gt 0 ]; then
    match=0
    for want in "${WANT_SPLITS[@]}"; do
      if [ "$want" = "$short" ] || [ "$want" = "$name" ]; then match=1; break; fi
    done
    [ "$match" = 1 ] || continue
  fi

  out="$OUT_DIR/paw_stats_${name}.pt"
  echo "==== split: $name ===="
  "$PY" paw_stats.py \
        --data-dir "$DATA_DIR" \
        --split-file "$split" \
        --min-atoms "$MIN_ATOMS" \
        --num-workers "$NUM_WORKERS" \
        --out "$out" \
        $VERIFY_FLAG
  rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "-> wrote $out"
    n_ok=$((n_ok + 1))
  elif [ "$rc" -eq 3 ]; then
    # Exit 3 == this split matched no present train files. Fall back to ALL files in
    # DATA_DIR (mirrors local training, which ignores the JSON split and globs the
    # data dir). On HPC every split has its own files, so this never triggers there.
    # Any OTHER non-zero exit is a real failure -- do NOT fall back (that would waste
    # hours re-reading every file); report and move on.
    echo "!! no present train files for $name -> falling back to ALL files in $DATA_DIR"
    if "$PY" paw_stats.py \
          --data-dir "$DATA_DIR" \
          --min-atoms "$MIN_ATOMS" \
          --num-workers "$NUM_WORKERS" \
          --out "$out" \
          $VERIFY_FLAG; then
      echo "-> wrote $out (fallback: all available files)"
      n_ok=$((n_ok + 1))
    else
      echo "-> skipped $name (no files available at all)"
    fi
  else
    echo "!! $name FAILED (exit $rc) -> not falling back; check the error log"
  fi
  echo
done

echo "Done. Compiled stats for $n_ok/${#splits[@]} splits into $OUT_DIR"
