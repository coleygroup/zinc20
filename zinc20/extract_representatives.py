"""
extract_representatives.py — Convert bitbirch-lean clustering output to a zinc_id list.

Reads a clustering pickle (list of lists of global smiles indices) and writes
one representative zinc_id per cluster to an output file compatible with
make_filter_plan.py --keep-ids.

The representative is the FIRST element of each cluster list (the centroid as
returned by bitbirch-lean).

ZINC ID normalisation: some tranches (e.g. AAADRM) emit bare numeric IDs
(e.g. '706457610') rather than the canonical 'ZINC001599460168' format. Both
modes normalise all IDs to 'ZINC' + 12-digit zero-padded number before writing.

Two lookup modes:

  --smi-list (streaming, recommended for ~100M scale):
      Loads representative indices into a set, then streams .smi files in order,
      emitting zinc_id whenever the running counter hits a representative index.
      Memory: O(|clusters|). No index file required.

  --zinc-id-index + --metadata (index mode, for ad-hoc/small runs):
      For each representative index, seeks to byte (idx * 16) in the binary
      index file and reads 16 bytes. Memory: O(1) per lookup.

Usage (streaming — recommended):
    python ./zinc20/extract_representatives.py \\
        --clusters clusters.pkl \\
        --smi-list smi_list.txt \\
        --output representatives.txt \\
        [--num-workers 8] [--verbose] [--charge-dist]

Usage (index mode):
    python ./zinc20/extract_representatives.py \\
        --clusters clusters.pkl \\
        --zinc-id-index zinc_id_index.bin \\
        --metadata zinc_id_index.json \\
        --output representatives.txt \\
        [--verbose]

Parallelism (streaming mode only):
    --num-workers/-j N  uses N worker processes.  Two phases:
      1. Count non-empty lines per file (to derive global index offsets).
      2. Extract zinc_ids from only the files that contain representatives.
    Both phases show tqdm bars when --verbose is set.

Charge distribution (streaming mode only, requires RDKit):
    --charge-dist  After extraction, compute the RDKit formal charge for each
    representative SMILES and print a summary table to stderr, e.g.:

       Charge         Count        %
      --------  ------------  -------
            -2         1,234    0.01%
            -1       123,456    1.23%
            +0     9,500,000   95.00%
            +1       375,310    3.76%
"""

import argparse
import pickle
import random
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
from tqdm import tqdm

try:
    from rdkit import Chem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

RECORD_SIZE = 16


def normalize_zinc_id(zinc_id: str) -> str:
    """Normalise a ZINC ID to the canonical 16-char ZINC000... format.

    Handles:
      'ZINC001599460168' -> 'ZINC001599460168'  (already canonical)
      'ZINC706457610'    -> 'ZINC000706457610'  (short ZINC-prefixed)
      '706457610'        -> 'ZINC000706457610'  (bare number, some tranches)
    """
    num = zinc_id[4:] if zinc_id.upper().startswith('ZINC') else zinc_id
    return 'ZINC' + num.zfill(12)


def load_clusters(path: str) -> list:
    with open(path, 'rb') as fh:
        return pickle.load(fh)


def _count_lines(path: str) -> int:
    """Count non-empty lines in a .smi file (mirrors the global_idx increment logic)."""
    count = 0
    with open(path) as fh:
        for line in fh:
            if line.strip():
                count += 1
    return count


def _extract_from_file(args: tuple) -> list:
    """Worker: binary I/O + numpy to extract target lines without per-line Python overhead.

    Reads in 64 MB chunks, finds all newline positions in one numpy vectorised call,
    then jumps directly to each target line by array index — non-target lines are
    never decoded or touched in Python.

    Args:
        args: (smi_path, start_global_idx, local_rep_indices, compute_charges)
              local_rep_indices: frozenset of *sorted* global non-empty-line indices.
              compute_charges: if True return (zinc_id, charge) tuples, else zinc_id strings.
              Charge is computed here in the worker so RDKit runs in parallel with I/O.
    """
    smi_path, start_idx, local_rep_indices, compute_charges = args
    sorted_targets = sorted(local_rep_indices)  # ascending global indices
    results = []
    CHUNK = 1 << 26  # 64 MB: large sequential reads to amortise NFS round-trip latency

    with open(smi_path, 'rb') as fh:
        carry = b''
        global_line = start_idx  # global non-empty-line count at start of (carry + chunk)
        tgt_ptr = 0

        while tgt_ptr < len(sorted_targets):
            raw = fh.read(CHUNK)
            data = carry + raw
            if not data:
                break

            arr = np.frombuffer(data, dtype=np.uint8)
            nl_idx = np.where(arr == ord('\n'))[0]

            if not len(nl_idx):
                carry = data
                if not raw:
                    break
                continue

            # Byte span of line i: [line_starts[i], nl_idx[i])
            line_starts = np.empty(len(nl_idx), dtype=np.int64)
            line_starts[0] = 0
            line_starts[1:] = nl_idx[:-1] + 1
            lengths = nl_idx - line_starts

            # Mirror _count_lines: skip empty lines (zero length) and bare-\r lines
            # (the latter handles \r\n Windows line endings transparently).
            non_empty = lengths > 0
            single = np.where(lengths == 1)[0]
            if len(single):
                cr = arr[line_starts[single]] == ord('\r')
                non_empty[single[cr]] = False

            ne_starts = line_starts[non_empty]
            ne_ends   = nl_idx[non_empty]
            n_ne = len(ne_starts)
            chunk_end_global = global_line + n_ne

            # Extract every target whose global index falls in this chunk.
            while tgt_ptr < len(sorted_targets) and sorted_targets[tgt_ptr] < chunk_end_global:
                li = sorted_targets[tgt_ptr] - global_line  # 0-based within chunk's non-empty lines
                raw_line = data[int(ne_starts[li]):int(ne_ends[li])]
                if raw_line.endswith(b'\r'):
                    raw_line = raw_line[:-1]
                line = raw_line.decode()
                parts = line.split()
                if len(parts) >= 2:
                    zinc_id = normalize_zinc_id(parts[1])
                    results.append((zinc_id, _formal_charge(parts[0])) if compute_charges else zinc_id)
                tgt_ptr += 1

            global_line = chunk_end_global
            carry = data[int(nl_idx[-1]) + 1:]
            if not raw:
                break

    return results


def _formal_charge(smi: str) -> int | None:
    """Return the RDKit formal charge for a SMILES string, or None if unparseable."""
    mol = Chem.MolFromSmiles(smi)
    return Chem.GetFormalCharge(mol) if mol is not None else None


def stream_mode(clusters, smi_list_path: str, output_path: str,
                verbose: bool = False, num_workers: int = 1,
                charge_dist: bool = False,
                seed: int | None = None) -> tuple[int, Counter | None]:
    """O(N) pass through .smi files; optionally parallelised across files.

    Returns:
        (n_written, charges) where charges is a Counter[int | None] when
        charge_dist=True, else None.
    """
    if seed is None:
        rep_indices = {c[0] for c in clusters if c}
    else:
        rng = random.Random(seed)
        rep_indices = {rng.choice(c) for c in clusters if c}
        print(f"  Random representative selection with seed={seed}.", file=sys.stderr)
    n_clusters = len(clusters)
    print(f"  {n_clusters:,} clusters, {len(rep_indices):,} unique representative indices.",
          file=sys.stderr)

    with open(smi_list_path) as fh:
        smi_paths = [line.rstrip('\n') for line in fh if line.strip()]

    if num_workers > 1:
        return _stream_mode_parallel(rep_indices, smi_paths, output_path,
                                     verbose, num_workers, charge_dist)
    else:
        return _stream_mode_sequential(rep_indices, smi_paths, output_path,
                                       verbose, charge_dist)


def _stream_mode_sequential(rep_indices: set, smi_paths: list, output_path: str,
                             verbose: bool,
                             charge_dist: bool) -> tuple[int, Counter | None]:
    found = 0
    global_idx = 0
    charges: Counter | None = Counter() if charge_dist else None

    with open(output_path, 'w') as out_fh:
        file_iter = tqdm(smi_paths, desc="smi files", unit="file") if verbose else smi_paths
        for smi_path in file_iter:
            with open(smi_path) as smi_fh:
                for line in smi_fh:
                    line = line.strip()
                    if not line:
                        continue
                    if global_idx in rep_indices:
                        parts = line.split()
                        if len(parts) >= 2:
                            zinc_id = normalize_zinc_id(parts[1])
                            out_fh.write(zinc_id + '\n')
                            found += 1
                            if charges is not None:
                                charges[_formal_charge(parts[0])] += 1
                            rep_indices.discard(global_idx)
                            if not rep_indices:
                                print(f"  All representatives found after "
                                      f"{global_idx+1:,} molecules.", file=sys.stderr)
                                return found, charges
                    global_idx += 1

    if rep_indices:
        print(f"[WARN] {len(rep_indices)} representative indices not found "
              f"(max index in .smi files: {global_idx - 1}).", file=sys.stderr)
    return found, charges


def _stream_mode_parallel(rep_indices: set, smi_paths: list, output_path: str,
                           verbose: bool, num_workers: int,
                           charge_dist: bool) -> tuple[int, Counter | None]:
    # Phase 1: count non-empty lines per file to determine global index offsets.
    print(f"  Phase 1: counting lines across {len(smi_paths):,} files "
          f"({num_workers} workers)...", file=sys.stderr)
    with Pool(num_workers) as pool:
        count_iter = pool.imap(_count_lines, smi_paths)
        if verbose:
            count_iter = tqdm(count_iter, total=len(smi_paths),
                              desc="counting lines", unit="file",
                              miniters=50, maxinterval=10000)
        line_counts = list(count_iter)

    # Compute per-file starting global index.
    start_indices = [0] * len(smi_paths)
    for i in range(1, len(smi_paths)):
        start_indices[i] = start_indices[i - 1] + line_counts[i - 1]

    # Phase 2: partition rep_indices by file using a single sort + binary search.
    # The naive approach (iterate all rep_indices for each file) is O(|rep_indices| × n_files)
    # which is infeasible at 100M × 10K scale.  Sorting once and using searchsorted
    # reduces this to O(|rep_indices| log |rep_indices| + n_files log |rep_indices|).
    print(f"  Sorting {len(rep_indices):,} representative indices...", file=sys.stderr)
    reps_sorted = np.fromiter(rep_indices, dtype=np.int64, count=len(rep_indices))
    reps_sorted.sort()

    tasks = []
    for smi_path, start_idx, count in zip(smi_paths, start_indices, line_counts):
        lo = int(np.searchsorted(reps_sorted, start_idx))
        hi = int(np.searchsorted(reps_sorted, start_idx + count))
        if lo < hi:
            local_reps = frozenset(reps_sorted[lo:hi].tolist())
            tasks.append((smi_path, start_idx, local_reps, charge_dist))

    print(f"  Phase 2: extracting from {len(tasks):,} files that contain representatives "
          f"({num_workers} workers)...", file=sys.stderr)
    found = 0
    charges: Counter | None = Counter() if charge_dist else None

    with Pool(num_workers) as pool, open(output_path, 'w') as out_fh:
        results_iter = pool.imap(_extract_from_file, tasks)
        if verbose:
            results_iter = tqdm(results_iter, total=len(tasks),
                                desc="extracting", unit="file",
                                miniters=50, maxinterval=10000)
        for records in results_iter:
            for record in records:
                if charge_dist:
                    zinc_id, charge = record
                    out_fh.write(zinc_id + '\n')
                    charges[charge] += 1
                else:
                    out_fh.write(record + '\n')
                found += 1

    missing = len(rep_indices) - found
    if missing > 0:
        print(f"[WARN] {missing} representative indices not found in any .smi file.",
              file=sys.stderr)
    return found, charges


def print_charge_distribution(charges: Counter) -> None:
    total = sum(charges.values())
    invalid = charges.pop(None, 0)

    print("\nFormal charge distribution:", file=sys.stderr)
    print(f"  {'Charge':>8}  {'Count':>12}  {'%':>7}", file=sys.stderr)
    print(f"  {'-'*8}  {'-'*12}  {'-'*7}", file=sys.stderr)
    for charge in sorted(charges):
        pct = 100 * charges[charge] / total
        print(f"  {charge:>+8}  {charges[charge]:>12,}  {pct:>6.2f}%", file=sys.stderr)
    if invalid:
        pct = 100 * invalid / total
        print(f"  {'invalid':>8}  {invalid:>12,}  {pct:>6.2f}%", file=sys.stderr)
    print(f"  {'':8}  {total:>12,}  {'100.00%':>7}", file=sys.stderr)


def index_mode(clusters, index_path: str, output_path: str, verbose: bool = False):
    """O(1) random-access lookup per representative."""
    with open(index_path, 'rb') as idx_fh, open(output_path, 'w') as out_fh:
        written = 0
        cluster_iter = (tqdm(clusters, desc="clusters", unit="cluster", total=len(clusters))
                        if verbose else clusters)
        for cluster in cluster_iter:
            if not cluster:
                continue
            rep_idx = cluster[0]
            idx_fh.seek(rep_idx * RECORD_SIZE)
            raw = idx_fh.read(RECORD_SIZE)
            if len(raw) < RECORD_SIZE:
                print(f"[WARN] index too short for representative index {rep_idx}",
                      file=sys.stderr)
                continue
            zinc_id = raw.decode('ascii').rstrip('\x00')
            out_fh.write(zinc_id + '\n')
            written += 1
    return written


def main():
    parser = argparse.ArgumentParser(
        description="Convert bitbirch-lean clustering output to a zinc_id keep-list.")
    parser.add_argument('--clusters', required=True,
                        help="Pickle file: list of lists of global smiles indices.")
    parser.add_argument('--output', required=True,
                        help="Output text file: one zinc_id per line.")
    # Mode A: streaming
    parser.add_argument('--smi-list',
                        help="Ordered .smi path list (streaming mode, recommended).")
    # Mode B: index
    parser.add_argument('--zinc-id-index',
                        help="Binary index file from build_zinc_id_index.py (index mode).")
    parser.add_argument('--metadata',
                        help="JSON metadata file from build_zinc_id_index.py (index mode).")
    parser.add_argument('--verbose', '-v', action='store_true',
                        help="Show tqdm progress bars.")
    parser.add_argument('--num-workers', '-j', type=int, default=1,
                        help="Number of parallel workers for streaming mode (default: 1).")
    parser.add_argument('--charge-dist', action='store_true',
                        help="Compute and print the formal-charge distribution of representatives "
                             "using RDKit. Only valid with --smi-list.")
    parser.add_argument('--seed', type=int, default=None,
                        help="Random seed for representative selection. "
                             "When omitted, the cluster centroid (first element) is used. "
                             "When set, one member is chosen uniformly at random per cluster.")
    args = parser.parse_args()

    if not args.smi_list and not args.zinc_id_index:
        parser.error("Provide either --smi-list (streaming) or "
                     "--zinc-id-index + --metadata (index mode).")
    if args.charge_dist and not args.smi_list:
        parser.error("--charge-dist requires --smi-list (SMILES are not available in index mode).")
    if args.charge_dist and not RDKIT_AVAILABLE:
        parser.error("--charge-dist requires RDKit. Install with: pip install rdkit")

    print("Loading clustering pickle...", file=sys.stderr)
    clusters = load_clusters(args.clusters)
    print(f"  {len(clusters):,} clusters loaded.", file=sys.stderr)

    if args.smi_list:
        print("Mode: streaming (reading .smi files).", file=sys.stderr)
        written, charges = stream_mode(clusters, args.smi_list, args.output,
                                       verbose=args.verbose, num_workers=args.num_workers,
                                       charge_dist=args.charge_dist, seed=args.seed)
    else:
        print("Mode: binary index lookup.", file=sys.stderr)
        written = index_mode(clusters, args.zinc_id_index, args.output, verbose=args.verbose)
        charges = None

    print(f"\n{written:,} representative zinc_ids written to {args.output}",
          file=sys.stderr)
    if charges is not None:
        print_charge_distribution(charges)
    print("Next step: pass --output to make_filter_plan.py --keep-ids", file=sys.stderr)


if __name__ == '__main__':
    main()
