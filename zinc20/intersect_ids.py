"""
intersect_ids.py — Compute the intersection of two ZINC ID files.

Reads file A entirely into a set, then streams file B, writing only IDs
that are present in both files to the output. Reports counts to stderr.

Both input files are expected to contain canonical ZINC IDs (ZINC + 12-digit
zero-padded, e.g. ZINC001599460168), one per line. Comment lines (starting
with '#') and blank lines are ignored.

Usage:
    python ./zinc20/intersect_ids.py \\
        --ids-a  /path/to/property_keep_ids.txt \\
        --ids-b  /path/to/sdf_zinc_ids.txt \\
        --output /path/to/intersected_keep_ids.txt
"""

import argparse
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute intersection of two ZINC ID files.")
    parser.add_argument('--ids-a', required=True,
                        help="First ID file. Loaded into memory as a set.")
    parser.add_argument('--ids-b', required=True,
                        help="Second ID file. Streamed; intersection written to output.")
    parser.add_argument('--output', required=True,
                        help="Output file: intersection IDs, one per line.")
    args = parser.parse_args()

    # Load file A into a set.
    print(f"[INFO] Loading {args.ids_a} ...", file=sys.stderr)
    set_a: set[str] = set()
    with open(args.ids_a) as fh:
        for line in fh:
            v = line.strip()
            if v and not v.startswith('#'):
                set_a.add(v)
    print(f"[INFO]   {len(set_a):,} IDs in file A.", file=sys.stderr)

    # Stream file B, write intersection.
    print(f"[INFO] Streaming {args.ids_b}, writing intersection ...", file=sys.stderr)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or '.', exist_ok=True)

    n_b = 0
    n_intersect = 0
    with open(args.ids_b) as in_fh, open(args.output, 'w') as out_fh:
        for line in in_fh:
            v = line.strip()
            if not v or v.startswith('#'):
                continue
            n_b += 1
            if v in set_a:
                out_fh.write(v + '\n')
                n_intersect += 1

    print(f"[INFO]   {n_b:,} IDs in file B.", file=sys.stderr)
    print(f"[INFO]   {n_intersect:,} IDs in intersection "
          f"({n_intersect/max(n_b,1)*100:.1f}% of B).", file=sys.stderr)
    print(f"[INFO] Output written to {args.output}", file=sys.stderr)


if __name__ == '__main__':
    main()
