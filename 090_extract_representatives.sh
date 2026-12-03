#!/usr/bin/env bash
# 090_extract_representatives.sh — One random member per cluster (seeded by SEED).
#
# Maps the cluster indices back to ZINC IDs through FILTERED_SMI_LIST and
# writes REPRESENTATIVES (one ZINC ID per line).  Prints the formal-charge
# distribution of the representatives.
#
#   sbatch 090_extract_representatives.sh
#
# Next: 100_make_filter_plan.sh

#SBATCH --job-name=zinc20_090_extract_representatives
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=00:30:00
#SBATCH --mem=180G
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --requeue

WORKERS="${WORKERS:-46}"

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env

python -m zinc20.extract_representatives \
    --clusters    "$CLUSTER_DIR/clusters.pkl" \
    --smi-list    "$FILTERED_SMI_LIST" \
    --output      "$REPRESENTATIVES" \
    --num-workers "$WORKERS" \
    --seed        "$SEED" \
    --charge-dist \
    --verbose
