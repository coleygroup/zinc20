"""
make_filter_plan.py — Create per-file filter manifests from master index + keep-IDs list.

After clustering, you have a list of representative ZINC IDs. This script uses the
master index to find which SDF files contain those IDs and writes:
  - One "keep IDs" file per SDF file (in --plan-dir)
  - A manifest TSV: sdf_file, keep_ids_file, output_sdf_file

Only SDF files that actually contain at least one representative are included —
so your SLURM array only processes files that need work.

Usage:
    python ./zinc20/make_filter_plan.py \\
        --index          master_index.csv \\
        --keep-ids       representatives.txt \\
        --output-sdf-dir /scratch/filtered_sdfs \\
        --plan-dir       /scratch/filter_plan \\
        --manifest       /scratch/filter_plan/manifest.tsv \\
        --reactivity     ABC

The manifest is used directly by the SLURM array job.
"""

import argparse
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from zinc20.reactivity import add_reactivity_arg, parse_reactivity, tranche_reactivity
from zinc20.mw_logp import add_mw_logp_args, parse_excluded, tranche_excluded


def load_keep_ids(path: str) -> set:
    keep = set()
    with open(path) as fh:
        for line in fh:
            zinc_id = line.strip()
            if zinc_id and not zinc_id.startswith('#'):
                keep.add(zinc_id)
    return keep


def build_file_to_ids_csv(index_path: str, keep_ids: set, allowed: set,
                          excluded_mw: frozenset, excluded_logp: frozenset) -> tuple[dict, int, int, int, int]:
    """Scan a CSV index and return (file_to_ids, scanned, skipped, missing_keep_ids, saved)."""
    file_to_ids: dict[str, list] = {}
    found_ids: set = set()
    scanned = skipped = saved = 0
    with open(index_path, newline='') as fh:
        reader = csv.DictReader(fh)
        for row in tqdm(reader, desc="Scanning index", unit=" rows", miniters=500_000, file=sys.stderr):
            scanned += 1
            if tranche_reactivity(row['tranche_id']) not in allowed:
                skipped += 1
                continue
            if tranche_excluded(row['tranche_id'], excluded_mw, excluded_logp):
                skipped += 1
                continue
            if row['zinc_id'] in keep_ids:
                file_to_ids.setdefault(row['file_path'], []).append(row['zinc_id'])
                found_ids.add(row['zinc_id'])
                saved += 1
    missing_keep_ids = len(keep_ids - found_ids)
    return file_to_ids, scanned, skipped, missing_keep_ids, saved


def build_file_to_ids_parquet(index_path: str, keep_ids: set, allowed: set,
                              excluded_mw: frozenset, excluded_logp: frozenset) -> tuple[dict, int, int, int, int]:
    """Load a Parquet index using vectorised pandas ops and return (file_to_ids, scanned, skipped, missing_keep_ids, saved)."""
    df = pd.read_parquet(index_path)
    scanned = len(df)

    react_col = df['tranche_id'].map(tranche_reactivity)
    react_mask = react_col.isin(allowed)
    mw_logp_mask = ~df['tranche_id'].apply(lambda t: tranche_excluded(t, excluded_mw, excluded_logp))
    skipped = int((~react_mask | ~mw_logp_mask).sum())
    df = df[react_mask & mw_logp_mask]

    keep_mask = df['zinc_id'].isin(keep_ids)
    saved = int(keep_mask.sum())
    df = df[keep_mask]
    missing_keep_ids = len(keep_ids) - int(df['zinc_id'].nunique())

    file_to_ids = {
        fp: grp['zinc_id'].tolist()
        for fp, grp in tqdm(df.groupby('file_path'), desc="Grouping by file", unit=" files", file=sys.stderr)
    }
    return file_to_ids, scanned, skipped, missing_keep_ids, saved


def _write_plan_file(sdf_path: str, ids: list, plan_dir: str, output_sdf_dir: str) -> tuple:
    basename = os.path.basename(sdf_path)
    if basename.endswith('.sdf.gz'):
        out_name = basename[:-len('.sdf.gz')] + '.filtered.sdf'
    elif basename.endswith('.sdf'):
        out_name = basename[:-len('.sdf')] + '.filtered.sdf'
    else:
        out_name = basename + '.filtered.sdf'

    keep_ids_file = os.path.join(plan_dir, basename + '.keep_ids.txt')
    output_sdf_file = os.path.join(output_sdf_dir, out_name)

    with open(keep_ids_file, 'w') as fh:
        fh.write('\n'.join(ids) + '\n')

    return sdf_path, keep_ids_file, output_sdf_file


def main():
    parser = argparse.ArgumentParser(description="Generate per-file filter plans from index + keep-IDs.")
    parser.add_argument('--index', required=True, help="Master index CSV or Parquet.")
    parser.add_argument('--keep-ids', required=True,
                        help="Text file with one ZINC ID per line (the cluster representatives).")
    parser.add_argument('--output-sdf-dir', required=True,
                        help="Where filtered SDF files will be written (used to populate manifest).")
    parser.add_argument('--plan-dir', required=True,
                        help="Directory to write per-file keep-ID lists.")
    parser.add_argument('--manifest', required=True,
                        help="Output manifest TSV path (sdf_file, keep_ids_file, output_sdf_file).")
    parser.add_argument('--workers', type=int, default=8,
                        help="Thread-pool size for writing per-file keep-ID lists (default: 8).")
    add_reactivity_arg(parser)
    add_mw_logp_args(parser)
    args = parser.parse_args()

    allowed = parse_reactivity(args.reactivity)
    excluded_mw = parse_excluded(args.exclude_mw)
    excluded_logp = parse_excluded(args.exclude_logp)
    print(f"[INFO] Reactivity filter: '{args.reactivity}'", file=sys.stderr)
    if excluded_mw or excluded_logp:
        print(f"[INFO] MW/clogP filter: exclude MW={sorted(excluded_mw)}, "
              f"clogP={sorted(excluded_logp)}", file=sys.stderr)

    print("Loading keep-IDs...", file=sys.stderr)
    keep_ids = load_keep_ids(args.keep_ids)
    print(f"  {len(keep_ids)} representative IDs to keep.", file=sys.stderr)

    print("Scanning index...", file=sys.stderr)
    builder = build_file_to_ids_parquet if args.index.endswith('.parquet') else build_file_to_ids_csv
    file_to_ids, scanned, skipped, missing_keep_ids, saved = builder(
        args.index, keep_ids, allowed, excluded_mw, excluded_logp)

    print(f"  scanned {scanned:,} index rows total "
          f"({skipped:,} skipped by reactivity filter).", file=sys.stderr)
    print(f"  {missing_keep_ids:,} / {len(keep_ids):,} keep-IDs not found in the index.", file=sys.stderr)
    print(f"  {saved:,} molecules will be saved ({saved/max(scanned-skipped,1)*100:.2f}% of reactivity-passing rows).", file=sys.stderr)
    print(f"  {len(file_to_ids)} SDF files contain at least one representative.", file=sys.stderr)

    os.makedirs(args.plan_dir, exist_ok=True)
    os.makedirs(args.output_sdf_dir, exist_ok=True)

    sorted_items = sorted(file_to_ids.items())
    manifest_rows: list[tuple] = [None] * len(sorted_items)  # type: ignore[list-item]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_write_plan_file, sdf_path, ids, args.plan_dir, args.output_sdf_dir): i
            for i, (sdf_path, ids) in enumerate(sorted_items)
        }
        with tqdm(total=len(futures), desc="Writing plan files", unit=" files", file=sys.stderr, miniters=100000, maxinterval=1000000) as pbar:
            for future in as_completed(futures):
                i = futures[future]
                manifest_rows[i] = future.result()
                pbar.update()

    with open(args.manifest, 'w', newline='') as fh:
        writer = csv.writer(fh, delimiter='\t')
        writer.writerow(['sdf_file', 'keep_ids_file', 'output_sdf_file'])
        writer.writerows(manifest_rows)

    print(f"\nManifest written: {args.manifest}", file=sys.stderr)
    print(f"  {len(manifest_rows)} filter jobs to run.", file=sys.stderr)
    print(f"\nNext step: submit SLURM array job with --array=0-{len(manifest_rows)-1}", file=sys.stderr)


if __name__ == '__main__':
    main()
