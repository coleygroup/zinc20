#!/usr/bin/env bash
# 160_postfilter.sh — Re-apply the 040 property filters to the relaxed molblocks.
#
# Properties are recomputed from the 3D molblock that went into xTB, with the
# same thresholds as 040 (config.env).  Passing rows are written to
# POSTFILTER_DIR/hdf5/ (same schema as 150): this is the final dataset.
#
#   sbatch 160_postfilter.sh          # Step 1: per-file filtering (array)
#   bash   160_postfilter.sh merge    # Step 2: aggregate report + FINAL_KEEP_IDS
#
# Next: 170_pack_release.sh (compact copy for distribution)

#SBATCH --job-name=zinc20_160_postfilter
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-99%16
#SBATCH --time=08:00:00
#SBATCH --mem=180G
#SBATCH --cpus-per-task=48
#SBATCH --requeue

NUM_TASKS=100                # must match --array upper bound + 1
WORKERS="${WORKERS:-45}"    # <= --cpus-per-task

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
mkdir -p "$POSTFILTER_DIR"

if [ "${1:-}" = merge ]; then
    python -u -m zinc20.property_filter_hdf5 \
        --merge --out-dir "$POSTFILTER_DIR" --output "$FINAL_KEEP_IDS"
    exit 0
fi

ARGS=(
    --hdf5-dir    "$XTB_DIR/hdf5"
    --out-dir     "$POSTFILTER_DIR"
    --task-id     "${SLURM_ARRAY_TASK_ID:-0}"
    --num-tasks   "$NUM_TASKS"
    --num-workers "$WORKERS"
    --output-hdf5
)
[ -n "$ALLOWED_CHARGES" ]     && ARGS+=(--allowed-charges="$ALLOWED_CHARGES")
[ -n "$MAX_RING_SIZE" ]       && ARGS+=(--max-ring-size       "$MAX_RING_SIZE")
[ -n "$MAX_ROTATABLE_BONDS" ] && ARGS+=(--max-rotatable-bonds "$MAX_ROTATABLE_BONDS")
[ -n "$EXCLUDE_ELEMENTS" ]    && ARGS+=(--exclude-elements    "$EXCLUDE_ELEMENTS")
[ "$EXCLUDE_PAINS" = true ]   && ARGS+=(--exclude-pains)
[ -n "$MAX_MW" ]              && ARGS+=(--max-mw   "$MAX_MW")
[ -n "$MAX_LOGP" ]            && ARGS+=(--max-logp "$MAX_LOGP")
[ -n "$MIN_QED" ]             && ARGS+=(--min-qed  "$MIN_QED")

python -u -m zinc20.property_filter_hdf5 "${ARGS[@]}"
