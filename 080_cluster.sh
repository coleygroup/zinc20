#!/usr/bin/env bash
# 080_cluster.sh — BitBIRCH multiround clustering (Tanimoto threshold 0.65).
#
# Writes CLUSTER_DIR/clusters.pkl (list of clusters of global molecule indices).
# ~8.5 h and up to ~700 GB RAM for ~378M molecules.
#
#   sbatch 080_cluster.sh
#
# Next: 090_extract_representatives.sh

#SBATCH --job-name=zinc20_080_cluster
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=24:00:00
#SBATCH --mem=768G
#SBATCH --nodes=1
#SBATCH --ntasks=64

PROCESSES=60
MID_PROCESSES=15

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
mkdir -p "$CLUSTER_DIR"

bb multiround "$FPS_DIR" \
    --out-dir        "$CLUSTER_DIR" \
    --processes      "$PROCESSES" \
    --mid-processes  "$MID_PROCESSES" \
    --branching      "$CLUSTER_BRANCHING" \
    --threshold      "$CLUSTER_THRESHOLD" \
    --num-mid-rounds "$CLUSTER_MID_ROUNDS" \
    --verbose \
    --fork
