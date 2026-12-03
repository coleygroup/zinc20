#!/usr/bin/env bash
# 000_download_smi.sh — Download the ZINC20 3D .smi tranches (reactivity A/B/C).
#
# Sequential curl / aria2 downloads with retries; resume-safe (non-empty files
# are skipped), so re-submit until every tranche is present.
#
#   sbatch 000_download_smi.sh
#
# Next: 010_download_sdf.sh

#SBATCH --job-name=zinc20_000_download_smi
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=24:00:00
#SBATCH --mem=50G
#SBATCH --cpus-per-task=8

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
mkdir -p "$SMI_DIR"

python -m zinc20.download \
    --input      "$SMI_URIS" \
    --output-dir "$SMI_DIR" \
    --mode       smi \
    --task-id    0 \
    --num-tasks  1 \
    --reactivity "$REACTIVITY" \
    --aria2
