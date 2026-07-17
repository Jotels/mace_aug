#!/bin/bash
#SBATCH --mail-type=ALL
#SBATCH --job-name=neigh_stats
#SBATCH --partition=xeon24el8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=60GB
#SBATCH --time=4:00:00
# Per-job log names (%j = job id) so a new submission never truncates a running
# job's stdout out from under it (see get_stats.sh for the stale-fd rationale).
#SBATCH --output=get_neighbor_stats_%j.out
#SBATCH --error=get_neighbor_stats_%j.err

# Precompute the TRUE avg_num_neighbors per r_max for each split (neighbor_stats.py).
# This reads ONLY the CHGCAR header (positions + cell), never the density grid or
# augmentation blocks, so it is minutes-per-split, not hours -- much lighter than
# get_stats.sh. --time is set low accordingly. Output: stats/neighbor_stats_<split>.json,
# consumed by sweep/gen_configs.py to set avg_num_neighbors on the r_max axis.

module load Python/3.11.3-GCCcore-12.3.0
source .venv/bin/activate

set -u   # safe now that activation is done

REPO_ROOT="${REPO_ROOT:-$PWD}"
PY="${PY:-$REPO_ROOT/.venv/bin/python}"
CONFIG="${CONFIG:-$REPO_ROOT/config.yaml}"
SPLIT_DIR="${SPLIT_DIR:-$REPO_ROOT/data_splits}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/stats}"
# Parallel workers per split. Defaults to the SLURM allocation (cpus-per-task), or
# nproc when run outside SLURM. One file is processed per worker/core.
NUM_WORKERS="${NUM_WORKERS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}"
# r_max cutoffs to measure (space-separated). Defaults to neighbor_stats.py's own
# default (every distinct r_max the sweep touches).
R_MAXES="${R_MAXES:-4 6 8 10 12}"

# This is a SLURM job -- always runs on the cluster, so ALWAYS use the HPC data dir
# (project.hpc_data_dir), regardless of runtime.use_hpc_paths. Override with DATA_DIR.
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

mkdir -p "$OUT_DIR"

# Optional positional args pick which split(s) to run (e.g. `get_neighbor_stats.sh 1k`
# or `... full 50k`). Matches the short name (1k) or the full split name
# (mpfull2025_1k). No args -> run all splits.
WANT_SPLITS=("$@")

echo "python:    $PY"
echo "config:    $CONFIG"
echo "data dir:  $DATA_DIR"
echo "splits:    $SPLIT_DIR"
echo "out dir:   $OUT_DIR"
echo "workers:   $NUM_WORKERS"
echo "r_maxes:   $R_MAXES"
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

  if [ ${#WANT_SPLITS[@]} -gt 0 ]; then
    match=0
    for want in "${WANT_SPLITS[@]}"; do
      if [ "$want" = "$short" ] || [ "$want" = "$name" ]; then match=1; break; fi
    done
    [ "$match" = 1 ] || continue
  fi

  out="$OUT_DIR/neighbor_stats_${name}.json"
  echo "==== split: $name ===="
  "$PY" neighbor_stats.py \
        --data-dir "$DATA_DIR" \
        --split-file "$split" \
        --num-workers "$NUM_WORKERS" \
        --r-maxes $R_MAXES \
        --out "$out"
  rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "-> wrote $out"
    n_ok=$((n_ok + 1))
  elif [ "$rc" -eq 3 ]; then
    # Exit 3 == this split matched no present train files. Fall back to ALL files in
    # DATA_DIR (mirrors get_stats.sh). On HPC every split has its own files, so this
    # never triggers there. Any OTHER non-zero exit is a real failure -- report only.
    echo "!! no present train files for $name -> falling back to ALL files in $DATA_DIR"
    if "$PY" neighbor_stats.py \
          --data-dir "$DATA_DIR" \
          --num-workers "$NUM_WORKERS" \
          --r-maxes $R_MAXES \
          --out "$out"; then
      echo "-> wrote $out (fallback: all available files)"
      n_ok=$((n_ok + 1))
    else
      echo "-> skipped $name (no files available at all)"
    fi
  else
    echo "!! $name FAILED (exit $rc) -> check the error log"
  fi
  echo
done

echo "Done. Computed neighbor stats for $n_ok/${#splits[@]} splits into $OUT_DIR"
