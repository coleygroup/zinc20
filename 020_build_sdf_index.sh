#!/usr/bin/env bash
# 020_build_sdf_index.sh — Index every SDF record: ZINC ID -> (tranche, SDF file).
#
# Each array task indexes a chunk of the SDF file list (written on first use)
# and writes one partial CSV.  Finished tasks are skipped on re-submission.
#
#   sbatch 020_build_sdf_index.sh
#
# Next: 030_merge_sdf_index.sh

#SBATCH --job-name=zinc20_020_build_sdf_index
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-5
#SBATCH --time=04:00:00
#SBATCH --mem=600G
#SBATCH --cpus-per-task=128
#SBATCH --requeue

NUM_TASKS=6                                   # must match --array upper bound + 1
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}"

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
mkdir -p "$INDEX_PARTIAL_DIR" "$(dirname "$SDF_FILE_LIST")"

# Every task writes the same sorted list; the atomic mv makes the race harmless.
if [ ! -s "$SDF_FILE_LIST" ]; then
    find "$SDF_DIR/" -name '*.sdf.gz' | sort > "$SDF_FILE_LIST.$SLURM_ARRAY_TASK_ID.tmp"
    mv -f "$SDF_FILE_LIST.$SLURM_ARRAY_TASK_ID.tmp" "$SDF_FILE_LIST"
fi

OUTPUT_CSV="$INDEX_PARTIAL_DIR/task_${SLURM_ARRAY_TASK_ID}.csv"
if [[ -s "$OUTPUT_CSV" ]] && [[ ! -f "${OUTPUT_CSV}.ckpt" ]]; then
    echo "Task $SLURM_ARRAY_TASK_ID: already complete ($OUTPUT_CSV)"
    exit 0
fi

python -m zinc20.build_index \
    --file-list  "$SDF_FILE_LIST" \
    --output     "$OUTPUT_CSV" \
    --task-id    "$SLURM_ARRAY_TASK_ID" \
    --num-tasks  "$NUM_TASKS" \
    --workers    "$WORKERS" \
    --reactivity "$REACTIVITY"
