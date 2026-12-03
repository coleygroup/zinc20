#!/usr/bin/env bash
# 110_extract_sdfs.sh — Copy the representative records out of the raw SDFs.
#
# One output SDF per raw SDF, named <raw basename>.filtered.sdf, so every file
# name still starts with its 6-letter tranche code (needed for the charge
# check in 120 and 150).  Resume-safe per output file.
#
#   sbatch 110_extract_sdfs.sh
#
# Next: 120_sample_test_set.sh

#SBATCH --job-name=zinc20_110_extract_sdfs
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-5
#SBATCH --time=06:00:00
#SBATCH --mem=500G
#SBATCH --cpus-per-task=64

NUM_TASKS=6                  # must match --array upper bound + 1
WORKERS="${WORKERS:-60}"    # <= --cpus-per-task

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env

python -m zinc20.filter_sdf \
    --manifest  "$PLAN_MANIFEST" \
    --task-id   "$SLURM_ARRAY_TASK_ID" \
    --num-tasks "$NUM_TASKS" \
    --workers   "$WORKERS"
