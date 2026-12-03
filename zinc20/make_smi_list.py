"""
make_smi_list.py — Generate a deterministic sorted list of .smi file paths.

The order of paths in this file defines the global smiles index used by
bitbirch-lean clustering (and subsequently by build_zinc_id_index.py and
extract_representatives.py). The same --smi-dir will always produce the
same ordered list.

Usage:
    python ./zinc20/make_smi_list.py \\
        --smi-dir    /scratch/zinc20/smis \\
        --output     smi_list.txt \\
        --reactivity ABC \\
        --exclude-mw K \\
        --exclude-logp K
"""

import argparse
import glob
import os
import sys

from zinc20.reactivity import add_reactivity_arg, parse_reactivity, filter_paths_by_tranche_reactivity
from zinc20.mw_logp import add_mw_logp_args, parse_excluded, filter_paths_by_tranche_mw_logp


def main():
    parser = argparse.ArgumentParser(
        description="Generate a deterministic sorted list of .smi file paths.")
    parser.add_argument('--smi-dir', required=True,
                        help="Root directory containing .smi files (XX/YYYY/TRANCHE.smi structure).")
    parser.add_argument('--output', required=True,
                        help="Output file: one absolute path per line.")
    add_reactivity_arg(parser)
    add_mw_logp_args(parser)
    args = parser.parse_args()

    smi_dir = os.path.abspath(args.smi_dir)
    if not os.path.isdir(smi_dir):
        print(f"[ERROR] --smi-dir does not exist: {smi_dir}", file=sys.stderr)
        sys.exit(1)

    # Change to smi_dir so glob returns relative paths for sorting,
    # then convert to absolute paths for the output file.
    orig_dir = os.getcwd()
    os.chdir(smi_dir)
    rel_paths = sorted(glob.glob('**/*.smi', recursive=True))
    os.chdir(orig_dir)

    allowed = parse_reactivity(args.reactivity)
    before = len(rel_paths)
    rel_paths = filter_paths_by_tranche_reactivity(rel_paths, allowed)
    print(f"[INFO] Reactivity filter '{args.reactivity}': "
          f"{len(rel_paths)}/{before} .smi files retained.", file=sys.stderr)

    excluded_mw = parse_excluded(args.exclude_mw)
    excluded_logp = parse_excluded(args.exclude_logp)
    if excluded_mw or excluded_logp:
        before = len(rel_paths)
        rel_paths = filter_paths_by_tranche_mw_logp(rel_paths, excluded_mw, excluded_logp)
        print(f"[INFO] MW/clogP filter (exclude MW={sorted(excluded_mw)}, "
              f"clogP={sorted(excluded_logp)}): "
              f"{len(rel_paths)}/{before} .smi files retained.", file=sys.stderr)

    abs_paths = [os.path.join(smi_dir, p) for p in rel_paths]

    with open(args.output, 'w') as fh:
        for p in abs_paths:
            fh.write(p + '\n')

    print(f"{len(abs_paths)} .smi files written to {args.output}", file=sys.stderr)


if __name__ == '__main__':
    main()
