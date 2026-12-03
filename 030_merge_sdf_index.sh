#!/usr/bin/env bash
# 030_merge_sdf_index.sh — Merge the partial index CSVs into master_index.parquet.
#
#   sbatch 030_merge_sdf_index.sh
#
# Next: 040_property_filter_smiles.sh

#SBATCH --job-name=zinc20_030_merge_sdf_index
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=01:00:00
#SBATCH --mem=190G
#SBATCH --cpus-per-task=32

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
mkdir -p "$(dirname "$MASTER_INDEX")"

python -m zinc20.merge_index \
    --input-dir  "$INDEX_PARTIAL_DIR" \
    --output     "$MASTER_INDEX" \
    --parquet \
    --reactivity "$REACTIVITY"
