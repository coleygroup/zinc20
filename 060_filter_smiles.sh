#!/usr/bin/env bash
# 060_filter_smiles.sh — Write .smi files that contain only INTERSECT_IDS.
#
# Output keeps the XX/YYYY/XXYYYY.smi layout under FILTERED_SMI_DIR.
# Resume-safe (non-empty outputs are skipped).
#
#   sbatch 060_filter_smiles.sh
#
# Next: 070_fingerprints.sh

#SBATCH --job-name=zinc20_060_filter_smiles
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-8
#SBATCH --time=04:00:00
#SBATCH --mem=200G
#SBATCH --cpus-per-task=64
#SBATCH --requeue

NUM_TASKS=9                  # must match --array upper bound + 1
WORKERS="${WORKERS:-60}"    # <= --cpus-per-task

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
mkdir -p "$FILTERED_SMI_DIR"

python -m zinc20.filter_smiles \
    --keep-ids   "$INTERSECT_IDS" \
    --smi-list   "$SMI_LIST" \
    --smi-root   "$SMI_DIR" \
    --output-dir "$FILTERED_SMI_DIR" \
    --task-id    "$SLURM_ARRAY_TASK_ID" \
    --num-tasks  "$NUM_TASKS" \
    --workers    "$WORKERS"
