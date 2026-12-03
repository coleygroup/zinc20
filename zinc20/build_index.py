"""
build_index.py — Build a ZINC ID → (tranche, file_path) index from SDF files.

Parses SDF files without RDKit: the ZINC ID is always on the first line of each
record, so we just scan for record boundaries. Supports .sdf and .sdf.gz.

Designed for SLURM array usage: up to 100 tasks, each processing a chunk of SDF
files in parallel using multiprocessing within the node.

Usage (SLURM array task — #SBATCH --array=0-99 in the shell script):
    python ./zinc20/build_index.py \\
        --file-list  sdf_file_list.txt \\
        --output     indices/partial/task_${SLURM_ARRAY_TASK_ID}.csv \\
        --task-id    $SLURM_ARRAY_TASK_ID \\
        --num-tasks  100 \\
        --workers    16 \\
        --reactivity ABC

Local usage (process all files as one chunk, 2 workers):
    python ./zinc20/build_index.py \\
        --file-list  sdf_file_list.txt \\
        --output     my_index.csv \\
        --task-id    0 \\
        --num-tasks  1 \\
        --workers    2 \\
        --reactivity ABC

The output CSV has columns: zinc_id, tranche_id, file_path

Resume / preemption support:
  A <output>.ckpt sidecar file records the abs path of each completed SDF file.
  On restart, already-done files are skipped and rows are appended to the existing
  output.  Completion is signalled by the absence of the .ckpt file.  Each file's
  rows are written as one buffered chunk and flushed before the .ckpt entry is
  written, so a mid-kill cannot produce partial rows without a matching checkpoint.
"""

import argparse
import csv
import gzip
import io
import multiprocessing
import os
import re
import sys

from zinc20.chunking import get_chunk, read_lines
from zinc20.reactivity import add_reactivity_arg, parse_reactivity, filter_paths_by_tranche_reactivity
from zinc20.mw_logp import add_mw_logp_args, parse_excluded, filter_paths_by_tranche_mw_logp


# Tranche code is the first 6 uppercase letters of the filename basename.
# e.g. GDIDML.xaa.sdf.gz  →  GDIDML
_TRANCHE_RE = re.compile(r'^([A-Z]{6})')


def tranche_from_path(path: str) -> str:
    basename = os.path.basename(path)
    m = _TRANCHE_RE.match(basename)
    return m.group(1) if m else "UNKNOWN"


def iter_zinc_ids(filepath: str):
    """Yield ZINC IDs by scanning SDF record boundaries (no RDKit needed)."""
    open_fn = gzip.open if filepath.endswith('.gz') else open
    try:
        with open_fn(filepath, 'rt', encoding='utf-8', errors='replace') as fh:
            zinc_id = None
            for line in fh:
                line = line.rstrip('\n').rstrip('\r')
                if zinc_id is None:
                    # First non-empty line of a new record is the molecule name
                    if line.strip():
                        zinc_id = line.strip()
                elif line == '$$$$':
                    if zinc_id:
                        yield zinc_id
                    zinc_id = None
    except Exception as exc:
        print(f"[WARN] Could not read {filepath}: {exc}", file=sys.stderr)


def _index_file_worker(filepath: str) -> tuple[str, list]:
    """Worker function: returns (filepath, list_of_rows).

    Each row is [zinc_id, tranche_id, abs_file_path].
    Designed to be called in a multiprocessing.Pool.
    """
    tranche = tranche_from_path(filepath)
    abs_path = os.path.abspath(filepath)
    rows = [[zinc_id, tranche, abs_path] for zinc_id in iter_zinc_ids(filepath)]
    return filepath, rows


def main():
    parser = argparse.ArgumentParser(description="Build ZINC ID → (tranche, file) index from SDF files.")
    parser.add_argument('--file-list', required=True,
                        help="Text file with one SDF path per line (e.g. sdf_file_list.txt).")
    parser.add_argument('--output', required=True, help="Output CSV path.")
    parser.add_argument('--task-id', type=int, required=True,
                        help="0-indexed task ID (set to $SLURM_ARRAY_TASK_ID).")
    parser.add_argument('--num-tasks', type=int, required=True,
                        help="Total number of array tasks (e.g. 100).")
    parser.add_argument('--workers', type=int, default=1,
                        help="Number of parallel workers for multiprocessing (default: 1).")
    add_reactivity_arg(parser)
    add_mw_logp_args(parser)
    args = parser.parse_args()

    all_files = read_lines(args.file_list)
    if not all_files:
        print("[ERROR] No files found in file list.", file=sys.stderr)
        sys.exit(1)

    allowed = parse_reactivity(args.reactivity)
    before = len(all_files)
    all_files = filter_paths_by_tranche_reactivity(all_files, allowed)
    print(f"[INFO] Reactivity filter '{args.reactivity}': "
          f"{len(all_files)}/{before} SDF files retained.", file=sys.stderr)

    excluded_mw = parse_excluded(args.exclude_mw)
    excluded_logp = parse_excluded(args.exclude_logp)
    if excluded_mw or excluded_logp:
        before = len(all_files)
        all_files = filter_paths_by_tranche_mw_logp(all_files, excluded_mw, excluded_logp)
        print(f"[INFO] MW/clogP filter (exclude MW={sorted(excluded_mw)}, "
              f"clogP={sorted(excluded_logp)}): "
              f"{len(all_files)}/{before} SDF files retained.", file=sys.stderr)

    ckpt_path = args.output + '.ckpt'

    # Determine resume state:
    #   output present, no .ckpt  → fully done, skip
    #   output present, .ckpt     → partial run, resume from checkpoint
    #   .ckpt present, no output  → stale checkpoint, start fresh
    #   neither                   → start fresh
    done_files: set[str] = set()
    if os.path.exists(args.output):
        if not os.path.exists(ckpt_path):
            print(f"[INFO] Task {args.task_id}: output already complete, skipping → {args.output}",
                  file=sys.stderr)
            sys.exit(0)
        with open(ckpt_path) as f:
            done_files = {line.strip() for line in f if line.strip()}
        print(f"[INFO] Task {args.task_id}: resuming — {len(done_files)} file(s) already done",
              file=sys.stderr)
    elif os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    files = get_chunk(all_files, args.task_id, args.num_tasks)
    if not files:
        print(f"[INFO] Task {args.task_id}: empty chunk (N={len(all_files)}, "
              f"num_tasks={args.num_tasks}). Nothing to do.", file=sys.stderr)
        sys.exit(0)

    remaining = [f for f in files if os.path.abspath(f) not in done_files]
    if not remaining:
        print(f"[INFO] Task {args.task_id}: all {len(files)} file(s) already done.", file=sys.stderr)
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
        sys.exit(0)

    skipped = len(files) - len(remaining)
    print(f"[INFO] Task {args.task_id}/{args.num_tasks}: "
          f"indexing {len(remaining)}/{len(files)} file(s) with {args.workers} worker(s)"
          + (f" ({skipped} already done)" if skipped else ""),
          file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or '.', exist_ok=True)
    open_mode = 'a' if done_files else 'w'

    def _write_file_result(fh, ckpt_fh, filepath, rows):
        """Write all rows for one SDF file as a single buffered chunk, then checkpoint.

        Buffering the full file's CSV text before writing ensures the write is
        effectively atomic: either all rows land on disk (after flush) or none do,
        so a mid-kill cannot leave partial rows without a matching checkpoint entry.
        """
        buf = io.StringIO()
        csv.writer(buf).writerows(rows)
        fh.write(buf.getvalue())
        fh.flush()
        ckpt_fh.write(os.path.abspath(filepath) + '\n')
        ckpt_fh.flush()

    total = 0
    with open(args.output, open_mode, newline='') as fh, \
         open(ckpt_path, 'a') as ckpt_fh:
        if open_mode == 'w':
            csv.writer(fh).writerow(['zinc_id', 'tranche_id', 'file_path'])
            fh.flush()

        if args.workers <= 1:
            for i, filepath in enumerate(remaining, 1):
                _, rows = _index_file_worker(filepath)
                _write_file_result(fh, ckpt_fh, filepath, rows)
                total += len(rows)
                print(f"  [{i}/{len(remaining)}] {os.path.basename(filepath)}: {len(rows)} records",
                      file=sys.stderr)
        else:
            with multiprocessing.Pool(args.workers) as pool:
                for i, (filepath, rows) in enumerate(
                    pool.imap(_index_file_worker, remaining), 1
                ):
                    _write_file_result(fh, ckpt_fh, filepath, rows)
                    total += len(rows)
                    print(f"  [{i}/{len(remaining)}] {os.path.basename(filepath)}: {len(rows)} records",
                          file=sys.stderr)

    os.remove(ckpt_path)
    print(f"Done. Task {args.task_id}: indexed {total} new records → {args.output}",
          file=sys.stderr)


if __name__ == '__main__':
    main()
