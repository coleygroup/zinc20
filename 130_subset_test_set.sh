#!/usr/bin/env bash
# 130_subset_test_set.sh — Diverse, MW-uniform 300-molecule subset of the test set.
#
# 100 molecules per charge class, uniform in MW over [225, 500) Da (25 Da
# bins), picked by quota-constrained MaxMin on ECFP4 + shepherd-score
# pharmacophore distance.  Its IDs are a subset of TEST_IDS, so the training
# exclusion does not change.  Runs in seconds; no Slurm needed.
#
#   bash 130_subset_test_set.sh
#
# Next: 140_build_relax_manifest.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env

python -u -m zinc20.subset_test_set \
    --input        "$TEST_SDF" \
    --output       "$TEST_SUBSET_SDF" \
    --n-per-charge "$TEST_SUBSET_PER_CHARGE" \
    --mw-min       "$TEST_SUBSET_MW_MIN" \
    --mw-max       "$TEST_SUBSET_MW_MAX" \
    --mw-bin       "$TEST_SUBSET_MW_BIN" \
    --ecfp-weight  "$TEST_SUBSET_ECFP_WEIGHT" \
    --seed         "$SEED"
