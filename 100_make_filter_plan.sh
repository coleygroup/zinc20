#!/usr/bin/env bash
# 100_make_filter_plan.sh — Which records to pull from which raw SDF file.
#
# Joins REPRESENTATIVES with the master index and writes, for every raw SDF
# that holds at least one representative, a keep-IDs file plus one manifest row
# (raw SDF, keep-IDs file, output SDF).
#
#   sbatch 100_make_filter_plan.sh
#
# Next: 110_extract_sdfs.sh

#SBATCH --job-name=zinc20_100_make_filter_plan
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=04:00:00
#SBATCH --mem=200G
#SBATCH --cpus-per-task=64

WORKERS="${WORKERS:-64}"

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
mkdir -p "$PLAN_DIR" "$REP_SDF_DIR"

python -m zinc20.make_filter_plan \
    --index          "$MASTER_INDEX" \
    --keep-ids       "$REPRESENTATIVES" \
    --output-sdf-dir "$REP_SDF_DIR" \
    --plan-dir       "$PLAN_DIR" \
    --manifest       "$PLAN_MANIFEST" \
    --reactivity     "$REACTIVITY" \
    --workers        "$WORKERS"
