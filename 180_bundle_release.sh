#!/usr/bin/env bash
# 180_bundle_release.sh — Bundle the packed release files (170) into a few tars.
#
# Zenodo allows at most 100 files per record, so the release HDF5s are grouped
# into NUM_TASKS uncompressed tars (the HDF5s are already gzip-compressed
# inside).  Each tar holds a contiguous run of files, split so the tars have
# about the same size, and is named after its first and last file, e.g.
# zinc20_xtb_molblock_charges_000-009.tar.  Every member is checked against
# 170's MD5SUMS.txt before the tar is renamed into place; finished tars are
# skipped, so re-submit to resume.
#
#   sbatch 180_bundle_release.sh          # Step 1: one task per tar
#   bash   180_bundle_release.sh summary  # Step 2: completeness check + TAR_MD5SUMS.txt
#
# Upload the tars in RELEASE_TAR_DIR plus zinc20_checksums.zip, which holds
# MD5SUMS.txt (per HDF5) and TAR_MD5SUMS.txt (per tar) in a zinc20_checksums/
# folder:  mkdir zinc20_checksums && cp "$RELEASE_TAR_DIR"/*MD5SUMS.txt zinc20_checksums/
#          && zip -rX zinc20_checksums.zip zinc20_checksums
# See "Using the released files" in the README.

#SBATCH --job-name=zinc20_180_bundle_release
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-9
#SBATCH --time=04:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --requeue

NUM_TASKS=10                 # number of tars; must match --array upper bound + 1

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
[ -f config.env ] || { echo "run from the repository root (config.env not found)" >&2; exit 1; }
source ./config.env
mkdir -p "$RELEASE_TAR_DIR"
[ -f "$RELEASE_DIR/MD5SUMS.txt" ] || { echo "ERROR: $RELEASE_DIR/MD5SUMS.txt missing (run 170 summary first)" >&2; exit 1; }

# Assign files to tars: file j goes to tar floor(K * (bytes before j + half of j) / total).
mapfile -t FILES < <(cd "$RELEASE_DIR" && ls molblock_charges_*.h5 | sort)
[ "${#FILES[@]}" -ge "$NUM_TASKS" ] || { echo "ERROR: fewer files than tars" >&2; exit 1; }
mapfile -t GROUP < <(cd "$RELEASE_DIR" && stat -c %s "${FILES[@]}" | awk -v k="$NUM_TASKS" '
    { s[NR] = $1; tot += $1 }
    END { for (i = 1; i <= NR; i++) { g = int(k * (c + s[i] / 2) / tot); if (g >= k) g = k - 1; print g; c += s[i] } }')

members() {                  # file names in tar $1
    for j in "${!FILES[@]}"; do [ "${GROUP[$j]}" -eq "$1" ] && echo "${FILES[$j]}"; done
    return 0
}
tar_name() {                 # zinc20_xtb_molblock_charges_<first>-<last>.tar
    local m first last; mapfile -t m < <(members "$1")
    [ "${#m[@]}" -gt 0 ] || { echo "ERROR: tar $1 is empty" >&2; exit 1; }
    first="${m[0]#molblock_charges_}"; last="${m[-1]#molblock_charges_}"
    echo "zinc20_xtb_molblock_charges_${first%.h5}-${last%.h5}.tar"
}

if [ "${1:-}" = summary ]; then
    missing=0
    for ((t = 0; t < NUM_TASKS; t++)); do
        [ -f "$RELEASE_TAR_DIR/$(tar_name "$t")" ] || { echo "missing $(tar_name "$t")"; missing=$((missing + 1)); }
    done
    echo "tars: $((NUM_TASKS - missing)) / $NUM_TASKS; leftover .tmp: $(find "$RELEASE_TAR_DIR" -maxdepth 1 -name "*.tmp" | wc -l)"
    du -sh --apparent-size "$RELEASE_TAR_DIR"
    [ "$missing" -eq 0 ] || { echo "incomplete: re-submit 180_bundle_release.sh" >&2; exit 1; }
    cp "$RELEASE_DIR/MD5SUMS.txt" "$RELEASE_TAR_DIR/"
    (cd "$RELEASE_TAR_DIR" && md5sum ./*.tar > TAR_MD5SUMS.txt)
    echo "wrote $RELEASE_TAR_DIR/TAR_MD5SUMS.txt"
    exit 0
fi

TASK="${SLURM_ARRAY_TASK_ID:-0}"
OUT="$RELEASE_TAR_DIR/$(tar_name "$TASK")"
[ -f "$OUT" ] && { echo "$OUT exists, skipping"; exit 0; }
mapfile -t M < <(members "$TASK")
echo "Start: $(date) | $(basename "$OUT") | ${#M[@]} files"
rm -f "$OUT.tmp"
tar -cf "$OUT.tmp" -C "$RELEASE_DIR" "${M[@]}"
# Check: md5 of every member, read back from the tar, matches MD5SUMS.txt.
tar -xf "$OUT.tmp" --to-command='printf "%s  %s\n" "$(md5sum | cut -d" " -f1)" "$TAR_FILENAME"' \
    | diff - <(grep -F -f <(printf '%s\n' "${M[@]}") "$RELEASE_DIR/MD5SUMS.txt" | sort -k2) \
    || { echo "ERROR: md5 mismatch in $OUT.tmp" >&2; exit 1; }
mv "$OUT.tmp" "$OUT"
echo "Done: $(date) | $(du -h --apparent-size "$OUT" | cut -f1)"
