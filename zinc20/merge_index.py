"""
merge_index.py — Merge partial index CSVs (from HPC array jobs) into one master index.

Usage:
    python ./zinc20/merge_index.py --input-dir /scratch/indices --output master_index.csv

Optionally convert to Parquet (faster lookups at scale):
    python ./zinc20/merge_index.py --input-dir /scratch/indices --output master_index.parquet --parquet

Filter by reactivity (3rd character of tranche code, default ABC):
    python ./zinc20/merge_index.py --input-dir /scratch/indices --output master_index.csv \\
        --reactivity ABC

The master index CSV/Parquet has columns: zinc_id, tranche_id, file_path
"""

import argparse
import csv
import glob
import os
import sys

from zinc20.reactivity import add_reactivity_arg, parse_reactivity, tranche_reactivity
from zinc20.mw_logp import add_mw_logp_args, parse_excluded, tranche_excluded


def merge_to_csv(input_files: list, output_path: str, allowed: set,
                 excluded_mw: frozenset, excluded_logp: frozenset):
    written = 0
    skipped = 0
    with open(output_path, 'w', newline='') as out_fh:
        writer = csv.writer(out_fh)
        writer.writerow(['zinc_id', 'tranche_id', 'file_path'])
        for i, fpath in enumerate(input_files, 1):
            with open(fpath, 'r', newline='') as in_fh:
                reader = csv.reader(in_fh)
                header = next(reader, None)
                if header != ['zinc_id', 'tranche_id', 'file_path']:
                    print(f"[WARN] Unexpected header in {fpath}: {header}", file=sys.stderr)
                for row in reader:
                    if len(row) >= 2 and tranche_reactivity(row[1]) not in allowed:
                        skipped += 1
                        continue
                    if len(row) >= 2 and tranche_excluded(row[1], excluded_mw, excluded_logp):
                        skipped += 1
                        continue
                    writer.writerow(row)
                    written += 1
            print(f"  [{i}/{len(input_files)}] merged {os.path.basename(fpath)}", file=sys.stderr)
    print(f"  Reactivity/MW/clogP filter: {written} rows kept, {skipped} rows skipped.", file=sys.stderr)
    return written


def merge_to_parquet(input_files: list, output_path: str, allowed: set,
                     excluded_mw: frozenset, excluded_logp: frozenset):
    try:
        import pandas as pd
    except ImportError:
        print("[ERROR] pandas is required for Parquet output. Use --no-parquet for CSV.", file=sys.stderr)
        sys.exit(1)

    chunks = []
    for i, fpath in enumerate(input_files, 1):
        df = pd.read_csv(fpath, dtype=str)
        chunks.append(df)
        print(f"  [{i}/{len(input_files)}] loaded {os.path.basename(fpath)}: {len(df)} rows", file=sys.stderr)

    master = pd.concat(chunks, ignore_index=True)
    before = len(master)
    master = master[master['tranche_id'].apply(lambda t: tranche_reactivity(t) in allowed)]
    master = master[~master['tranche_id'].apply(lambda t: tranche_excluded(t, excluded_mw, excluded_logp))]
    print(f"  Reactivity/MW/clogP filter: {len(master)}/{before} rows retained.", file=sys.stderr)
    master.to_parquet(output_path, index=False)
    return len(master)


def main():
    parser = argparse.ArgumentParser(description="Merge partial ZINC index CSVs into one master index.")
    parser.add_argument('--input-dir', required=True, help="Directory containing partial index CSV files.")
    parser.add_argument('--output', required=True, help="Output path (.csv or .parquet).")
    parser.add_argument('--parquet', action='store_true', help="Write as Parquet instead of CSV.")
    parser.add_argument('--glob', default='*.csv', help="Glob pattern for input files (default: *.csv).")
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

    pattern = os.path.join(args.input_dir, args.glob)
    input_files = sorted(glob.glob(pattern))
    if not input_files:
        print(f"[ERROR] No files matching {pattern}", file=sys.stderr)
        sys.exit(1)

    print(f"Merging {len(input_files)} index files...", file=sys.stderr)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or '.', exist_ok=True)

    if args.parquet or args.output.endswith('.parquet'):
        total = merge_to_parquet(input_files, args.output, allowed, excluded_mw, excluded_logp)
    else:
        total = merge_to_csv(input_files, args.output, allowed, excluded_mw, excluded_logp)

    print(f"Done. Total records: {total} → {args.output}", file=sys.stderr)


if __name__ == '__main__':
    main()
