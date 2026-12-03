"""
extract_sdf_ids.py — Extract ZINC IDs from all SDF records in a directory.

Scans every .sdf (or .sdf.gz) file and reads the first line of each
$$$$-delimited record as the ZINC ID. No RDKit required — pure string I/O.

Designed to produce the true set of IDs that exist in the output SDF files
(e.g. zinc20_prop_filtered/) so that downstream SMILES-based analysis only
covers molecules whose SDF records actually survived the filtering pipeline.

Usage:
    python ./zinc20/extract_sdf_ids.py \\
        --sdf-dir /scratch/zinc20_prop_filtered \\
        --output  sdf_zinc_ids.txt \\
        --workers 60

Output: one ZINC ID per line, in arbitrary order (order follows SDF file order
within each worker, but file processing order across workers is non-deterministic).
"""

import argparse
import gzip
import multiprocessing
import os
import sys


# ── Utilities ─────────────────────────────────────────────────────────────────

def collect_sdf_files(sdf_dir: str) -> list[str]:
    """Return a sorted list of SDF file paths from sdf_dir (searched recursively)."""
    paths = []
    for root, _dirs, files in os.walk(sdf_dir):
        for fname in files:
            if fname.endswith('.sdf') or fname.endswith('.sdf.gz'):
                paths.append(os.path.join(root, fname))
    return sorted(paths)


# ── Worker ────────────────────────────────────────────────────────────────────

def _iter_zinc_ids(sdf_path: str):
    """Yield ZINC IDs by scanning SDF record boundaries (no RDKit needed).

    The SDF format places the molecule name (ZINC ID) on the first non-empty
    line of each record. Records are delimited by '$$$$'.
    """
    open_fn = gzip.open if sdf_path.endswith('.gz') else open
    try:
        with open_fn(sdf_path, 'rt', encoding='utf-8', errors='replace') as fh:
            zinc_id: str | None = None
            for line in fh:
                line = line.rstrip('\n').rstrip('\r')
                if zinc_id is None:
                    if line.strip():
                        zinc_id = line.strip()
                elif line == '$$$$':
                    if zinc_id:
                        yield zinc_id
                    zinc_id = None
    except Exception as exc:
        print(f"[WARN] Could not read {sdf_path}: {exc}", file=sys.stderr)


def _extract_ids_from_file(sdf_path: str) -> list[str]:
    """Return all ZINC IDs from a single SDF file as a list (pool-worker entry point)."""
    return list(_iter_zinc_ids(sdf_path))


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract ZINC IDs from SDF records in a directory (no RDKit needed).")
    parser.add_argument('--sdf-dir', required=True,
                        help="Directory containing .sdf (or .sdf.gz) files.")
    parser.add_argument('--output', required=True,
                        help="Output file: one ZINC ID per line.")
    parser.add_argument('--workers', '-j', type=int, default=1,
                        help="Parallel worker processes (default: 1).")
    args = parser.parse_args()

    sdf_files = collect_sdf_files(args.sdf_dir)
    if not sdf_files:
        print(f"[ERROR] No SDF files found in {args.sdf_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] {len(sdf_files):,} SDF files to scan with {args.workers} worker(s).",
          file=sys.stderr)

    total = 0
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or '.', exist_ok=True)

    with open(args.output, 'w') as out_fh:
        if args.workers <= 1:
            for i, sdf_path in enumerate(sdf_files, 1):
                ids = _extract_ids_from_file(sdf_path)
                if ids:
                    out_fh.write('\n'.join(ids) + '\n')
                total += len(ids)
                if i % 500 == 0 or i == len(sdf_files):
                    print(f"  [{i}/{len(sdf_files)}] {total:,} IDs so far.", file=sys.stderr)
        else:
            with multiprocessing.Pool(args.workers) as pool:
                for i, ids in enumerate(
                    pool.imap(_extract_ids_from_file, sdf_files, chunksize=4), 1
                ):
                    if ids:
                        out_fh.write('\n'.join(ids) + '\n')
                    total += len(ids)
                    if i % 500 == 0 or i == len(sdf_files):
                        print(f"  [{i}/{len(sdf_files)}] {total:,} IDs so far.",
                              file=sys.stderr)

    print(f"[INFO] Done. {total:,} ZINC IDs written to {args.output}", file=sys.stderr)


if __name__ == '__main__':
    main()
