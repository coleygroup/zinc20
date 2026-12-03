"""
filter_smiles.py — Filter .smi files by a global ZINC ID keep-set.

Streams .smi files in parallel, writing only lines whose ZINC ID is in the
keep set. Preserves the source directory structure relative to --smi-root,
so that make_smi_list.py can be run on the output directory unchanged.

No RDKit needed — pure string I/O with ZINC ID normalisation.

Designed for HPC array jobs. Input .smi files come from --smi-list, distributed
across SLURM tasks (--task-id / --num-tasks) and within each node across
--workers multiprocessing workers (fork copy-on-write for the keep-IDs frozenset).

Resume-safe: output files that already exist and are non-empty are skipped.
Empty output files (no molecules matched) are removed so that make_smi_list.py
naturally skips tranches with no surviving molecules.

Usage (SLURM array, e.g. #SBATCH --array=0-5):
    python ./zinc20/filter_smiles.py \\
        --keep-ids   intersected_keep_ids.txt \\
        --smi-list   smi_list_druglike.txt \\
        --smi-root   /scratch/zinc20/smis \\
        --output-dir /scratch/zinc20/smis_filtered \\
        --task-id    $SLURM_ARRAY_TASK_ID \\
        --num-tasks  6 \\
        --workers    60

Local usage (all files, single task):
    python ./zinc20/filter_smiles.py \\
        --keep-ids   intersected_keep_ids.txt \\
        --smi-list   smi_list_druglike.txt \\
        --smi-root   /path/to/smis \\
        --output-dir /path/to/smis_filtered \\
        --task-id 0 --num-tasks 1 --workers 4
"""

import argparse
import multiprocessing
import os
import sys

from zinc20.chunking import get_chunk


# Module-level keep-IDs set. Set in the parent process before forking workers
# so all workers inherit a copy-on-write reference — no pickling of the large set.
_KEEP_IDS: frozenset = frozenset()


# ── Utilities ─────────────────────────────────────────────────────────────────

def normalize_zinc_id(zinc_id: str) -> str:
    """Normalise a ZINC ID to the canonical ZINC + 12-digit zero-padded format."""
    num = zinc_id[4:] if zinc_id.upper().startswith('ZINC') else zinc_id
    return 'ZINC' + num.zfill(12)


def load_keep_ids(path: str) -> frozenset:
    ids: set[str] = set()
    with open(path) as fh:
        for line in fh:
            zinc_id = line.strip()
            if zinc_id and not zinc_id.startswith('#'):
                ids.add(zinc_id)
    return frozenset(ids)


# ── Filter worker ─────────────────────────────────────────────────────────────

def _filter_one_smi(args: tuple) -> tuple[str, int, int]:
    """Filter a single .smi file, keeping lines whose ZINC ID is in _KEEP_IDS.

    Returns (output_path, n_scanned, n_written).
    n_scanned == -1 means the file was skipped (output already exists).
    """
    smi_path, smi_root, output_dir = args

    rel_path = os.path.relpath(smi_path, smi_root)
    output_path = os.path.join(output_dir, rel_path)

    # Resume: skip if output exists and is non-empty.
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print(f"[SKIP] {output_path}", file=sys.stderr)
        return output_path, -1, -1

    if not os.path.isfile(smi_path):
        print(f"[WARN] Input not found, skipping: {smi_path}", file=sys.stderr)
        return output_path, 0, 0

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or '.', exist_ok=True)

    n_scanned = 0
    n_written = 0

    with open(smi_path, 'r', buffering=1 << 20) as in_fh, \
         open(output_path, 'w') as out_fh:
        for raw_line in in_fh:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            n_scanned += 1
            zinc_id = normalize_zinc_id(parts[1])
            if zinc_id in _KEEP_IDS:
                out_fh.write(raw_line)  # preserve original formatting for bitbirch-lean
                n_written += 1

    # Remove empty output files so make_smi_list.py skips them.
    if n_written == 0 and os.path.exists(output_path):
        os.remove(output_path)
        print(f"[INFO] No matches in {os.path.basename(smi_path)}; output removed.",
              file=sys.stderr)

    return output_path, n_scanned, n_written


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter .smi files by a global ZINC ID keep-set, preserving directory structure.")
    parser.add_argument('--keep-ids', required=True,
                        help="Text file with one ZINC ID per line (e.g. intersected_keep_ids.txt).")
    parser.add_argument('--smi-list', required=True,
                        help="Ordered list of .smi file paths (from make_smi_list.py).")
    parser.add_argument('--smi-root', required=True,
                        help="Root directory of the source .smi files. Used to compute "
                             "relative paths for preserving directory structure in --output-dir.")
    parser.add_argument('--output-dir', required=True,
                        help="Root directory to write filtered .smi files "
                             "(same XX/YYYY/XXYYYY.smi structure as --smi-root).")
    parser.add_argument('--task-id', type=int, required=True,
                        help="0-indexed SLURM array task ID.")
    parser.add_argument('--num-tasks', type=int, required=True,
                        help="Total number of SLURM array tasks.")
    parser.add_argument('--workers', type=int, default=1,
                        help="Within-node parallel workers (default: 1).")
    args = parser.parse_args()

    # Read the ordered .smi path list.
    all_paths: list[str] = []
    with open(args.smi_list) as fh:
        for line in fh:
            p = line.strip()
            if p and not p.startswith('#'):
                all_paths.append(p)

    if not all_paths:
        print(f"[ERROR] No .smi paths found in {args.smi_list}", file=sys.stderr)
        sys.exit(1)

    chunk = get_chunk(all_paths, args.task_id, args.num_tasks)
    if not chunk:
        print(f"[INFO] Task {args.task_id}: empty chunk "
              f"(N={len(all_paths)}, num_tasks={args.num_tasks}). Nothing to do.",
              file=sys.stderr)
        sys.exit(0)

    print(f"[INFO] Task {args.task_id}/{args.num_tasks}: "
          f"{len(chunk)} file(s), {args.workers} worker(s)", file=sys.stderr)

    # Load keep-IDs into module-level global BEFORE forking workers (fork COW sharing).
    print(f"[INFO] Loading keep-IDs from {args.keep_ids} ...", file=sys.stderr)
    global _KEEP_IDS
    _KEEP_IDS = load_keep_ids(args.keep_ids)
    print(f"[INFO]   {len(_KEEP_IDS):,} IDs loaded.", file=sys.stderr)

    smi_root = os.path.abspath(args.smi_root)
    os.makedirs(args.output_dir, exist_ok=True)

    worker_args = [
        (smi_path, smi_root, args.output_dir)
        for smi_path in chunk
    ]

    total_scanned = total_written = 0

    if args.workers <= 1:
        for i, wargs in enumerate(worker_args, 1):
            output_path, n_scanned, n_written = _filter_one_smi(wargs)
            if n_scanned >= 0:
                total_scanned += n_scanned
                total_written += n_written
            if i % 100 == 0 or i == len(chunk):
                print(f"  [{i}/{len(chunk)}] total kept so far: {total_written:,}/{total_scanned:,}",
                      file=sys.stderr)
    else:
        with multiprocessing.Pool(args.workers) as pool:
            for i, (output_path, n_scanned, n_written) in enumerate(
                pool.imap(_filter_one_smi, worker_args, chunksize=4), 1
            ):
                if n_scanned >= 0:
                    total_scanned += n_scanned
                    total_written += n_written
                if i % 100 == 0 or i == len(chunk):
                    print(f"  [{i}/{len(chunk)}] total kept so far: {total_written:,}/{total_scanned:,}",
                          file=sys.stderr)

    print(f"[INFO] Done. Task {args.task_id}: "
          f"scanned {total_scanned:,}, kept {total_written:,} molecules.",
          file=sys.stderr)


if __name__ == '__main__':
    main()
