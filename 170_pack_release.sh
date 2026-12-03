#!/usr/bin/env bash
# 170_pack_release.sh — Lossless compact copy of the final dataset for release.
#
# HDF5 filters do not apply to variable-length strings, so /molblocks is stored
# uncompressed in the 150/160 files (~96% of their size).  This step re-encodes
# the molblocks as a gzip-compressed uint8 buffer + offsets (charges unchanged;
# see zinc20/pack_hdf5.py), about 5x smaller.  One output per input, same file
# names.  Each output is checked row by row against its source before it is
# renamed into place; finished files are skipped, so re-submit to resume.
#
#   sbatch 170_pack_release.sh          # Step 1: pack (array; any file count)
#   bash   170_pack_release.sh summary  # Step 2: completeness check + MD5SUMS.txt
#
# The inverse (release file -> 160 layout) is `python -m zinc20.pack_hdf5 unpack`.

#SBATCH --job-name=zinc20_170_pack_release
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-39
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=1
#SBATCH --requeue

NUM_TASKS=40                 # must match --array upper bound + 1

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
SRC_DIR="$POSTFILTER_DIR/hdf5"
mkdir -p "$RELEASE_DIR"

mapfile -t FILES < <(ls "$SRC_DIR"/molblock_charges_*.h5 | sort)
[ "${#FILES[@]}" -gt 0 ] || { echo "ERROR: no HDF5 files in $SRC_DIR (run 160 first)" >&2; exit 1; }

if [ "${1:-}" = summary ]; then
    n_dst=$(find "$RELEASE_DIR" -maxdepth 1 -name "molblock_charges_*.h5" | wc -l)
    n_tmp=$(find "$RELEASE_DIR" -maxdepth 1 -name "*.tmp" | wc -l)
    echo "packed $n_dst / ${#FILES[@]} files; leftover .tmp: $n_tmp"
    du -sh --apparent-size "$SRC_DIR" "$RELEASE_DIR"
    if [ "$n_dst" -eq "${#FILES[@]}" ] && [ "$n_tmp" -eq 0 ]; then
        (cd "$RELEASE_DIR" && md5sum molblock_charges_*.h5 > MD5SUMS.txt)
        echo "wrote $RELEASE_DIR/MD5SUMS.txt"
    else
        echo "incomplete: re-submit 170_pack_release.sh" >&2; exit 1
    fi
    exit 0
fi

# Task i packs files i, i + NUM_TASKS, i + 2*NUM_TASKS, ...
TASK="${SLURM_ARRAY_TASK_ID:-0}"
for ((k = TASK; k < ${#FILES[@]}; k += NUM_TASKS)); do
    src="${FILES[$k]}"
    dst="$RELEASE_DIR/$(basename "$src")"
    rm -f "$dst.tmp"                 # partial output from a preempted run
    python -u -m zinc20.pack_hdf5 pack --src "$src" --dst "$dst" --level "$RELEASE_GZIP_LEVEL"
done
