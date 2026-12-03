"""
build_zinc_id_index.py — Build a binary index: global smiles index → zinc_id.

Reads .smi files in the exact order produced by make_smi_list.py. For each
molecule line (SMILES ZINC_ID), extracts the ZINC ID and writes it as a
fixed-width 16-byte record. This allows O(1) random access: to look up global
index N, seek to byte N*16 and read 16 bytes.

ZINC20 IDs are nominally 16 ASCII characters (e.g. ZINC001599460168), but some
tranches (e.g. AAADRM) emit bare numeric IDs without the 'ZINC' prefix or
zero-padding (e.g. '706457610'). All IDs are normalised to the canonical
16-char format before writing: 'ZINC' + 12-digit zero-padded number.

Outputs:
  --index     Binary file. Each record = 16 bytes. Size = N * 16 bytes.
  --metadata  JSON file with total_count, record_size, and per-file stats.

Usage:
    python ./zinc20/build_zinc_id_index.py \\
        --smi-list smi_list.txt \\
        --index zinc_id_index.bin \\
        --metadata zinc_id_index.json
"""

import argparse
import json
import os
import sys

RECORD_SIZE = 16  # canonical ZINC IDs are always 16 ASCII chars


def normalize_zinc_id(zinc_id: str) -> str:
    """Normalise a ZINC ID to the canonical 16-char ZINC000... format.

    Handles:
      'ZINC001599460168' -> 'ZINC001599460168'  (already canonical)
      'ZINC706457610'    -> 'ZINC000706457610'  (short ZINC-prefixed)
      '706457610'        -> 'ZINC000706457610'  (bare number, some tranches)
    """
    num = zinc_id[4:] if zinc_id.upper().startswith('ZINC') else zinc_id
    return 'ZINC' + num.zfill(12)


def main():
    parser = argparse.ArgumentParser(
        description="Build a fixed-width binary index: global smiles index -> zinc_id.")
    parser.add_argument('--smi-list', required=True,
                        help="Ordered .smi path list from make_smi_list.py.")
    parser.add_argument('--index', required=True,
                        help="Output binary index file (16 bytes per zinc_id).")
    parser.add_argument('--metadata', required=True,
                        help="Output JSON metadata file.")
    args = parser.parse_args()

    with open(args.smi_list) as fh:
        smi_paths = [line.rstrip('\n') for line in fh if line.strip()]

    print(f"Building index from {len(smi_paths)} .smi files...", file=sys.stderr)

    file_stats = []
    global_idx = 0

    with open(args.index, 'wb') as idx_fh:
        for smi_path in smi_paths:
            file_start = global_idx
            file_count = 0

            with open(smi_path) as smi_fh:
                for line in smi_fh:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 2:
                        print(f"[WARN] skipping malformed line in {smi_path}: {line!r}",
                              file=sys.stderr)
                        continue
                    zinc_id = normalize_zinc_id(parts[1])
                    idx_fh.write(zinc_id.encode('ascii'))
                    global_idx += 1
                    file_count += 1

            file_stats.append({
                'path': smi_path,
                'start_idx': file_start,
                'count': file_count,
            })

            if global_idx % 5_000_000 < file_count:
                print(f"  {global_idx:,} molecules indexed...", file=sys.stderr)

    metadata = {
        'total_count': global_idx,
        'record_size': RECORD_SIZE,
        'files': file_stats,
    }
    with open(args.metadata, 'w') as fh:
        json.dump(metadata, fh, indent=2)

    print(f"\nDone. {global_idx:,} molecules indexed.", file=sys.stderr)
    print(f"  Binary index: {args.index} ({os.path.getsize(args.index):,} bytes)",
          file=sys.stderr)
    print(f"  Metadata:     {args.metadata}", file=sys.stderr)


if __name__ == '__main__':
    main()
