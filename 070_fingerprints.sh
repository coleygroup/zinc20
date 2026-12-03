#!/usr/bin/env bash
# 070_fingerprints.sh — ECFP4 fingerprints of the filtered SMILES (bitbirch-lean).
#
# Writes FILTERED_SMI_LIST first.  Its order defines the global molecule index
# used by clustering (080) and by representative extraction (090); do not
# regenerate it between those steps.
#
#   sbatch 070_fingerprints.sh
#
# Next: 080_cluster.sh

#SBATCH --job-name=zinc20_070_fingerprints
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=02:00:00
#SBATCH --mem=300G
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
mkdir -p "$FPS_DIR"

python -m zinc20.make_smi_list \
    --smi-dir    "$FILTERED_SMI_DIR" \
    --output     "$FILTERED_SMI_LIST" \
    --reactivity "$REACTIVITY"

mapfile -t smi_paths < "$FILTERED_SMI_LIST"
bb fps-from-smiles "${smi_paths[@]}" \
    --out-dir   "$FPS_DIR" \
    --name      "$FP_NAME" \
    --num-parts 200 \
    --processes 50 \
    --verbose
