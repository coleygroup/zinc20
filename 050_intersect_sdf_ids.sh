#!/usr/bin/env bash
# 050_intersect_sdf_ids.sh — Keep only property-passing IDs that have a 3D conformer.
#
# Collects every ZINC ID present in the raw SDFs (SDF_IDS) and intersects it
# with PROPERTY_KEEP_IDS -> INTERSECT_IDS, the set that is clustered.
#
#   sbatch 050_intersect_sdf_ids.sh
#
# Next: 060_filter_smiles.sh

#SBATCH --job-name=zinc20_050_intersect_sdf_ids
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=04:00:00
#SBATCH --mem=200G
#SBATCH --cpus-per-task=64
#SBATCH --requeue

WORKERS="${WORKERS:-60}"    # <= --cpus-per-task

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env

python -m zinc20.extract_sdf_ids \
    --sdf-dir "$SDF_DIR" \
    --output  "$SDF_IDS" \
    --workers "$WORKERS"

python -m zinc20.intersect_ids \
    --ids-a  "$PROPERTY_KEEP_IDS" \
    --ids-b  "$SDF_IDS" \
    --output "$INTERSECT_IDS"
