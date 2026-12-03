#!/usr/bin/env bash
# 120_sample_test_set.sh — Charge-stratified 1000-molecule held-out test set.
#
# Streams the representative SDFs, assigns bond orders and formal charges from
# the ZINC SMILES (template repair, the same as 150), and reservoir-samples
# TEST_N molecules with at least TEST_MIN_PER_CHARGE per charge class
# (-1, 0, +1); the rest follows the natural charge prior.
#
# Writes TEST_SDF and TEST_IDS.  Must finish before 150, which excludes
# TEST_IDS from training.
#
#   sbatch 120_sample_test_set.sh
#
# Next: 130_subset_test_set.sh

#SBATCH --job-name=zinc20_120_sample_test_set
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=12:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=32

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
mkdir -p "$TEST_DIR"

python -u -m zinc20.sample_test_set \
    --sdf-dir        "$REP_SDF_DIR" \
    --smiles-dir     "$SMI_DIR" \
    --output         "$TEST_SDF" \
    --n-samples      "$TEST_N" \
    --min-per-charge "$TEST_MIN_PER_CHARGE" \
    --seed           "$SEED"

[ -s "$TEST_IDS" ] || { echo "ERROR: $TEST_IDS was not written" >&2; exit 1; }
