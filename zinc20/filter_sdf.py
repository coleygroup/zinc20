"""
filter_sdf.py — Filter SDF files to keep only specified ZINC IDs.

Designed for HPC array jobs. Reads a manifest (from make_filter_plan.py), takes
a chunk of rows, and processes each SDF file in parallel using multiprocessing.
No RDKit needed: parses record boundaries directly. Handles .sdf and .sdf.gz.

Usage (SLURM array task — #SBATCH --array=0-99 in the shell script):
    python ./zinc20/filter_sdf.py \\
        --manifest   /scratch/zinc20_filter_plan/manifest.tsv \\
        --task-id    $SLURM_ARRAY_TASK_ID \\
        --num-tasks  100 \\
        --workers    16

Local usage (process all manifest rows as one chunk, 2 workers):
    python ./zinc20/filter_sdf.py \\
        --manifest   manifest.tsv \\
        --task-id    0 \\
        --num-tasks  1 \\
        --workers    2

Pass --delete-input to remove each source SDF after successful filtering.
This is recommended at scale (~1TB) to avoid needing 2x storage.

Resume-safe: individual output files that already exist and are non-empty are skipped.

Exit codes:
  0 — success (even if 0 records matched in some files)
  1 — fatal error
"""

import argparse
import gzip
import multiprocessing
import os
import sys

from zinc20.chunking import get_chunk


def load_keep_ids(path: str) -> set:
    keep = set()
    with open(path) as fh:
        for line in fh:
            zinc_id = line.strip()
            if zinc_id and not zinc_id.startswith('#'):
                keep.add(zinc_id)
    return keep


def filter_sdf(input_path: str, keep_ids: set, output_path: str) -> tuple[int, int]:
    """
    Stream through input_path, write records whose ZINC ID is in keep_ids.
    Returns (n_scanned, n_written).
    """
    open_in = gzip.open if input_path.endswith('.gz') else open

    n_scanned = 0
    n_written = 0

    with open_in(input_path, 'rt', encoding='utf-8', errors='replace') as in_fh, \
         open(output_path, 'w', encoding='utf-8') as out_fh:

        record_lines = []
        zinc_id = None
        in_record = False

        for raw_line in in_fh:
            line = raw_line.rstrip('\n').rstrip('\r')

            if not in_record:
                if line.strip():
                    # First non-empty line of a new record = molecule name
                    zinc_id = line.strip()
                    record_lines = [raw_line]
                    in_record = True
                # else: blank line between records, skip
            else:
                record_lines.append(raw_line)
                if line == '$$$$':
                    n_scanned += 1
                    if zinc_id in keep_ids:
                        out_fh.writelines(record_lines)
                        n_written += 1
                    record_lines = []
                    zinc_id = None
                    in_record = False

    return n_scanned, n_written


def _read_manifest_rows(path: str) -> list[tuple[str, str, str]]:
    """Read manifest TSV (skip header). Returns list of (sdf_file, keep_ids_file, output_sdf)."""
    rows = []
    with open(path) as fh:
        next(fh)  # skip header
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 3:
                continue
            rows.append((parts[0], parts[1], parts[2]))
    return rows


def _filter_worker(args: tuple) -> tuple[str, int, int]:
    """Worker: filter one SDF file from a manifest row.

    args: (sdf_file, keep_ids_file, output_sdf, delete_input)
    Returns: (output_sdf, n_scanned, n_written) — n_scanned=-1 means skipped.
    """
    sdf_file, keep_ids_file, output_sdf, delete_input = args

    # Resume: skip if output already exists and is non-empty
    if os.path.exists(output_sdf) and os.path.getsize(output_sdf) > 0:
        print(f"[SKIP] {output_sdf}", file=sys.stderr)
        return output_sdf, -1, -1

    if not os.path.isfile(sdf_file):
        print(f"[WARN] Input not found, skipping: {sdf_file}", file=sys.stderr)
        return output_sdf, 0, 0

    keep_ids = load_keep_ids(keep_ids_file)
    os.makedirs(os.path.dirname(os.path.abspath(output_sdf)) or '.', exist_ok=True)

    n_scanned, n_written = filter_sdf(sdf_file, keep_ids, output_sdf)

    if n_written == 0 and os.path.exists(output_sdf):
        os.remove(output_sdf)
        print(f"[INFO] No matches in {os.path.basename(sdf_file)}; output removed.", file=sys.stderr)

    if delete_input:
        try:
            os.remove(sdf_file)
            print(f"[INFO] Deleted source: {sdf_file}", file=sys.stderr)
        except OSError as e:
            print(f"[WARN] Could not delete {sdf_file}: {e}", file=sys.stderr)

    return output_sdf, n_scanned, n_written


def main():
    parser = argparse.ArgumentParser(description="Filter SDF files by ZINC ID whitelist (manifest mode).")
    parser.add_argument('--manifest', required=True,
                        help="Manifest TSV from make_filter_plan.py "
                             "(columns: sdf_file, keep_ids_file, output_sdf_file).")
    parser.add_argument('--task-id', type=int, required=True,
                        help="0-indexed task ID (set to $SLURM_ARRAY_TASK_ID).")
    parser.add_argument('--num-tasks', type=int, required=True,
                        help="Total number of array tasks (e.g. 100).")
    parser.add_argument('--workers', type=int, default=1,
                        help="Number of parallel workers (default: 1).")
    parser.add_argument('--delete-input', action='store_true',
                        help="Delete each source SDF after successful filtering (~1TB savings).")
    args = parser.parse_args()

    all_rows = _read_manifest_rows(args.manifest)
    if not all_rows:
        print("[ERROR] No rows found in manifest.", file=sys.stderr)
        sys.exit(1)

    rows = get_chunk(all_rows, args.task_id, args.num_tasks)
    if not rows:
        print(f"[INFO] Task {args.task_id}: empty chunk (N={len(all_rows)}, "
              f"num_tasks={args.num_tasks}). Nothing to do.", file=sys.stderr)
        sys.exit(0)

    print(f"[INFO] Task {args.task_id}/{args.num_tasks}: "
          f"filtering {len(rows)} file(s) with {args.workers} worker(s)", file=sys.stderr)

    worker_args = [(sdf, keep, out, args.delete_input) for sdf, keep, out in rows]

    total_scanned = total_written = 0
    if args.workers <= 1:
        for i, wargs in enumerate(worker_args, 1):
            output_sdf, n_scanned, n_written = _filter_worker(wargs)
            if n_scanned >= 0:
                total_scanned += n_scanned
                total_written += n_written
                print(f"  [{i}/{len(rows)}] {os.path.basename(output_sdf)}: "
                      f"{n_written}/{n_scanned} kept", file=sys.stderr)
    else:
        with multiprocessing.Pool(args.workers) as pool:
            for i, (output_sdf, n_scanned, n_written) in enumerate(
                pool.imap(_filter_worker, worker_args), 1
            ):
                if n_scanned >= 0:
                    total_scanned += n_scanned
                    total_written += n_written
                    print(f"  [{i}/{len(rows)}] {os.path.basename(output_sdf)}: "
                          f"{n_written}/{n_scanned} kept", file=sys.stderr)

    print(f"Done. Task {args.task_id}: scanned {total_scanned}, kept {total_written} records.",
          file=sys.stderr)


if __name__ == '__main__':
    main()
