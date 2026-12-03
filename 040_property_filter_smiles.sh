#!/usr/bin/env bash
# 040_property_filter_smiles.sh — Property filter on all ZINC20 SMILES.
#
# Writes the global SMILES file list (SMI_LIST), then keeps molecules with net
# charge in {-1,0,+1}, rings <= 7 atoms, <= 7 rotatable bonds, no Si/P/I, no
# PAINS alert, MW <= 750, Crippen logP <= 7 and QED >= 0.2 (thresholds in
# config.env).  Output: PROPERTY_KEEP_IDS (one ZINC ID per line) plus a report
# in the log.  ~19 h on 64 CPUs for ~500M molecules.
#
#   sbatch 040_property_filter_smiles.sh
#
# Next: 050_intersect_sdf_ids.sh

#SBATCH --job-name=zinc20_040_property_filter_smiles
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=24:00:00
#SBATCH --mem=200G
#SBATCH --cpus-per-task=64

WORKERS="${WORKERS:-60}"    # <= --cpus-per-task

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
mkdir -p "$FILTER_DIR"

python -m zinc20.make_smi_list \
    --smi-dir    "$SMI_DIR" \
    --output     "$SMI_LIST" \
    --reactivity "$REACTIVITY"

ARGS=(
    --smi-list    "$SMI_LIST"
    --output      "$PROPERTY_KEEP_IDS"
    --num-workers "$WORKERS"
    --verbose
)
[ -n "$ALLOWED_CHARGES" ]     && ARGS+=(--allowed-charges="$ALLOWED_CHARGES")
[ -n "$MAX_RING_SIZE" ]       && ARGS+=(--max-ring-size       "$MAX_RING_SIZE")
[ -n "$MAX_ROTATABLE_BONDS" ] && ARGS+=(--max-rotatable-bonds "$MAX_ROTATABLE_BONDS")
[ -n "$EXCLUDE_ELEMENTS" ]    && ARGS+=(--exclude-elements    "$EXCLUDE_ELEMENTS")
[ "$EXCLUDE_PAINS" = true ]   && ARGS+=(--exclude-pains)
[ -n "$MAX_MW" ]              && ARGS+=(--max-mw   "$MAX_MW")
[ -n "$MAX_LOGP" ]            && ARGS+=(--max-logp "$MAX_LOGP")
[ -n "$MIN_QED" ]             && ARGS+=(--min-qed  "$MIN_QED")

python -m zinc20.property_filter_smiles "${ARGS[@]}"
