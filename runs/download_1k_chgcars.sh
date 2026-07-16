#!/bin/bash
# Download all CHGCAR files referenced by the 1k split (train + validation + test)
# from the cluster to a local directory.
#
# Files are named "<mp-id>.chgcar.lz4" (see paw_stats.material_id_from_file) and live
# flat under the cluster data dir (config project.hpc_data_dir). We pull the exact set
# of ids from the split JSON and rsync only those, so no full-dataset scan is needed.
#
# Run this from your LOCAL machine (it rsyncs FROM the cluster). Overridable via env:
#   REMOTE_HOST   ssh host/alias for the cluster        (default: nifl)
#   REMOTE_DIR    dataset dir on the cluster            (default: /home/scratch12/jels/MP_FULL_2025)
#   SPLIT_FILE    1k split JSON                          (default: <repo>/data_splits/datasplits_mpfull2025_1k.json)
#   LOCAL_DIR     where to write the CHGCARs            (default: <repo>/MP_DATA_1k)
#   EXT           file extension after the mp-id         (default: .chgcar.lz4)
#
#   ./runs/download_1k_chgcars.sh
#   REMOTE_HOST=nifl LOCAL_DIR=/scratch/chgcars ./runs/download_1k_chgcars.sh

set -euo pipefail

# Repo root = parent of this script's dir (runs/), so paths work from anywhere.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"

REMOTE_HOST="${REMOTE_HOST:-nifl}"
REMOTE_DIR="${REMOTE_DIR:-/home/scratch12/jels/MP_FULL_2025}"
SPLIT_FILE="${SPLIT_FILE:-$REPO_ROOT/data_splits/datasplits_mpfull2025_1k.json}"
LOCAL_DIR="${LOCAL_DIR:-$REPO_ROOT/MP_DATA_1k}"
EXT="${EXT:-.chgcar.lz4}"

if [ ! -f "$SPLIT_FILE" ]; then
  echo "Split file not found: $SPLIT_FILE" >&2
  exit 1
fi

mkdir -p "$LOCAL_DIR"

# Build the list of "<mp-id><EXT>" filenames from train+validation+test in the split.
# rsync --files-from reads names relative to REMOTE_DIR, one per line.
FILE_LIST="$(mktemp)"
trap 'rm -f "$FILE_LIST"' EXIT

python3 - "$SPLIT_FILE" "$EXT" > "$FILE_LIST" <<'PY'
import json, sys
split_file, ext = sys.argv[1], sys.argv[2]
with open(split_file) as f:
    split = json.load(f)
ids = []
seen = set()
for key in ("train", "validation", "test"):
    for mp_id in split.get(key, []):
        if mp_id not in seen:
            seen.add(mp_id)
            ids.append(mp_id)
for mp_id in ids:
    print(f"{mp_id}{ext}")
PY

N_REQUESTED="$(wc -l < "$FILE_LIST" | tr -d ' ')"

echo "remote:    $REMOTE_HOST:$REMOTE_DIR"
echo "split:     $SPLIT_FILE"
echo "local:     $LOCAL_DIR"
echo "requested: $N_REQUESTED unique CHGCAR files (train + validation + test)"
echo

# --files-from pulls exactly the listed names. A missing source file makes rsync warn
# and exit 23 (partial transfer) rather than abort, so a few absent ids don't kill the
# whole download. --info=progress2 shows an overall progress bar.
set +e
rsync -ah --info=progress2 --partial \
  --files-from="$FILE_LIST" \
  "$REMOTE_HOST:$REMOTE_DIR/" \
  "$LOCAL_DIR/"
rc=$?
set -e

N_LOCAL="$(find "$LOCAL_DIR" -maxdepth 1 -name "*${EXT}" -type f | wc -l | tr -d ' ')"
echo
echo "rsync exit: $rc"
echo "downloaded: $N_LOCAL files matching *${EXT} now in $LOCAL_DIR"
if [ "$rc" -ne 0 ] && [ "$rc" -ne 23 ]; then
  echo "rsync failed (exit $rc); see errors above." >&2
  exit "$rc"
fi
