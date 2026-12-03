#!/usr/bin/env bash
# 010_download_sdf.sh — Download the ZINC20 3D .sdf.gz shards (~1 TB).
#
# Resume-safe: complete shards are skipped; a shard interrupted mid-transfer
# keeps a .curl marker and is downloaded again on the next submission.
#
#   sbatch 010_download_sdf.sh
#
# Next: 020_build_sdf_index.sh

#SBATCH --job-name=zinc20_010_download_sdf
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-2
#SBATCH --time=24:00:00
#SBATCH --mem=50G
#SBATCH --cpus-per-task=4

NUM_TASKS=3        # must match --array upper bound + 1
USE_ARIA2=false    # true: aria2c -x 8 (faster, needs aria2c); false: curl with backoff

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
mkdir -p "$SDF_DIR"

ARGS=(
    --input       "$SDF_URIS"
    --output-dir  "$SDF_DIR"
    --mode        sdf_urls
    --task-id     "$SLURM_ARRAY_TASK_ID"
    --num-tasks   "$NUM_TASKS"
    --reactivity  "$REACTIVITY"
)
[ "$USE_ARIA2" = true ] && ARGS+=(--aria2)

python -m zinc20.download "${ARGS[@]}"
