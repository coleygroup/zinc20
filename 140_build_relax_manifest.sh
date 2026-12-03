#!/usr/bin/env bash
# 140_build_relax_manifest.sh — Sorted list of the representative SDFs for xTB.
#
# The order fixes which files each 150 array task processes, and therefore the
# row order of the output HDF5s.
#
#   bash 140_build_relax_manifest.sh
#
# Next: 150_relax_xtb.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env

find "$REP_SDF_DIR/" \( -name '*.sdf' -o -name '*.sdf.gz' \) -type f | sort > "$RELAX_MANIFEST"
N=$(wc -l < "$RELAX_MANIFEST")
[ "$N" -gt 0 ] || { echo "ERROR: no SDF files under $REP_SDF_DIR" >&2; exit 1; }
echo "$N SDF files -> $RELAX_MANIFEST"
