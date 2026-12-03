#!/usr/bin/env bash
# 150_relax_xtb.sh — Template charge repair + GFN2-xTB optimisation and charges.
#
# For every molecule in this task's chunk of RELAX_MANIFEST:
#   1. copy bond orders and formal charges from the ZINC SMILES onto the SDF
#      conformer and validate the result (closed shell, no implicit H, net
#      charge equal to the tranche charge); rejected molecules are skipped;
#   2. skip test-set molecules (TEST_IDS);
#   3. GFN2-xTB geometry optimisation in implicit water (ALPB) with the
#      molecule's total charge, then partial charges.
#
# Output: XTB_DIR/hdf5/molblock_charges_NNN.h5 (molblock title line = ZINC ID)
# and XTB_DIR/failed_zinc_ids.txt.  Checkpoints every 2000 molecules; finished
# tasks exit at once, so re-submit the same script to resume.
# ~1,730 node-hours (48 CPUs) for ~104M molecules.
#
#   sbatch 150_relax_xtb.sh
#
# Next: 160_postfilter.sh

#SBATCH --job-name=zinc20_150_relax_xtb
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-99
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=180G
#SBATCH --requeue

NUM_TASKS=100                # must match --array upper bound + 1
WORKERS="${WORKERS:-45}"    # < --cpus-per-task

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
export TMPDIR="${TMPDIR:-/tmp}"     # xTB scratch files
mkdir -p "$XTB_DIR"

[ -s "$RELAX_MANIFEST" ] || { echo "ERROR: run 140_build_relax_manifest.sh first" >&2; exit 1; }
[ -s "$TEST_IDS" ]       || { echo "ERROR: run 120_sample_test_set.sh first" >&2; exit 1; }

python -u -m zinc20.relax_charges \
    --manifest    "$RELAX_MANIFEST" \
    --save-dir    "$XTB_DIR" \
    --smiles-dir  "$SMI_DIR" \
    --exclude-ids "$TEST_IDS" \
    --task-id     "$SLURM_ARRAY_TASK_ID" \
    --num-tasks   "$NUM_TASKS" \
    --num-workers "$WORKERS" \
    --optimize \
    --resume
