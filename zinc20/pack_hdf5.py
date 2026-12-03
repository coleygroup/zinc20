"""
pack_hdf5.py — Lossless, compact re-encoding of the molblock/charges HDF5s
for distribution (Zenodo), and the inverse.

The training HDF5s store ``molblocks`` as variable-length UTF-8 strings.  HDF5
filters do not apply to vlen data (only the heap pointers are compressed), so
the molblock text is stored raw and makes up ~96% of each file.  ``pack``
stores the same bytes as one gzip-compressed uint8 buffer plus offsets:

  /molblock_bytes    uint8 (total_bytes,)   gzip, chunked
  /molblock_offsets  int64 (n + 1,)         molblock i = bytes[off[i]:off[i+1]]
  /charges           float32 (n, max_atoms) unchanged values, gzip + shuffle
  /charges_lengths   int32 (n,)             unchanged values
  attrs: everything from the source, plus format='molblock_bytes_v1'

``unpack`` rebuilds the original layout (``molblocks`` vlen UTF-8 str, gzip-4,
same chunking as the training files), byte-identical in content, so existing
readers (e.g. shepherd HeteroDatasetHDF5) work on its output.

Both commands verify every row of their output against their input before
renaming ``*.tmp`` into place, and skip outputs that already exist.

Usage::

    python -m zinc20.pack_hdf5 pack   --src IN.h5 --dst OUT.h5 [--level 9]
    python -m zinc20.pack_hdf5 unpack --src PACKED.h5 --dst OUT.h5
"""

import argparse
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

FORMAT = 'molblock_bytes_v1'
BLOCK = 100_000                  # molecules per read/write block
BYTES_CHUNK = 1 << 20            # 1 MiB chunks for the molblock buffer
UNPACK_MOLBLOCK_CHUNK = 2855     # chunking of the training files' molblocks
UNPACK_LEVEL = 4


def _copy_charges(src: h5py.File, dst: h5py.File, level: int, shuffle: bool) -> None:
    c = src['charges']
    dst.create_dataset('charges', shape=c.shape, dtype=c.dtype,
                       chunks=c.chunks or (min(1000, max(1, c.shape[0])), c.shape[1]),
                       compression='gzip', compression_opts=level, shuffle=shuffle)
    for s in range(0, c.shape[0], BLOCK):
        dst['charges'][s:s + BLOCK] = c[s:s + BLOCK]
    dst.create_dataset('charges_lengths', data=src['charges_lengths'][:],
                       compression='gzip', compression_opts=level, shuffle=shuffle)


def _verify_charges(a: h5py.File, b: h5py.File) -> None:
    if not np.array_equal(a['charges_lengths'][:], b['charges_lengths'][:]):
        raise RuntimeError('charges_lengths mismatch')
    n = a['charges'].shape[0]
    if a['charges'].shape != b['charges'].shape:
        raise RuntimeError(f"charges shape {a['charges'].shape} != {b['charges'].shape}")
    for s in range(0, n, BLOCK):
        if not np.array_equal(a['charges'][s:s + BLOCK], b['charges'][s:s + BLOCK]):
            raise RuntimeError(f'charges mismatch in rows {s}..{s + BLOCK}')


def _as_bytes(x) -> bytes:
    return x if isinstance(x, bytes) else x.encode('utf-8')


def pack(src_path: Path, dst_path: Path, level: int) -> None:
    tmp = dst_path.with_name(dst_path.name + '.tmp')
    with h5py.File(src_path, 'r') as src, h5py.File(tmp, 'w') as dst:
        mb = src['molblocks']
        n = mb.shape[0]
        if int(src.attrs.get('n_molecules', n)) != n:
            raise RuntimeError(f"n_molecules attr {src.attrs['n_molecules']} != {n} rows")
        for k, v in src.attrs.items():
            dst.attrs[k] = v
        dst.attrs['format'] = FORMAT

        buf = dst.create_dataset('molblock_bytes', shape=(0,), maxshape=(None,), dtype=np.uint8,
                                 chunks=(BYTES_CHUNK,), compression='gzip', compression_opts=level)
        offsets = np.zeros(n + 1, dtype=np.int64)
        pos = 0
        for s in range(0, n, BLOCK):
            items = [_as_bytes(x) for x in mb[s:s + BLOCK]]
            lens = np.fromiter((len(x) for x in items), dtype=np.int64, count=len(items))
            offsets[s + 1:s + 1 + len(items)] = pos + np.cumsum(lens)
            joined = np.frombuffer(b''.join(items), dtype=np.uint8)
            buf.resize((pos + joined.size,))
            buf[pos:] = joined
            pos += joined.size
        dst.create_dataset('molblock_offsets', data=offsets,
                           compression='gzip', compression_opts=level, shuffle=True)
        _copy_charges(src, dst, level, shuffle=True)

    # Verify every row from a fresh read of the written file.
    with h5py.File(src_path, 'r') as src, h5py.File(tmp, 'r') as dst:
        off = dst['molblock_offsets'][:]
        n = src['molblocks'].shape[0]
        if off.shape != (n + 1,) or off[-1] != dst['molblock_bytes'].shape[0]:
            raise RuntimeError('offsets inconsistent with buffer')
        for s in range(0, n, BLOCK):
            e = min(s + BLOCK, n)
            chunk = dst['molblock_bytes'][off[s]:off[e]].tobytes()
            base = off[s]
            for i, x in enumerate(src['molblocks'][s:e], start=s):
                if chunk[off[i] - base:off[i + 1] - base] != _as_bytes(x):
                    raise RuntimeError(f'molblock mismatch at row {i}')
        _verify_charges(src, dst)
        if dict(src.attrs) != {k: v for k, v in dst.attrs.items() if k != 'format'}:
            raise RuntimeError('attrs mismatch')
    os.replace(tmp, dst_path)


def unpack(src_path: Path, dst_path: Path) -> None:
    tmp = dst_path.with_name(dst_path.name + '.tmp')
    with h5py.File(src_path, 'r') as src, h5py.File(tmp, 'w') as dst:
        if src.attrs.get('format') != FORMAT:
            raise RuntimeError(f"{src_path}: not a {FORMAT} file")
        off = src['molblock_offsets'][:]
        n = off.size - 1
        for k, v in src.attrs.items():
            if k != 'format':
                dst.attrs[k] = v
        mb = dst.create_dataset('molblocks', shape=(n,), dtype=h5py.string_dtype('utf-8'),
                                chunks=(min(UNPACK_MOLBLOCK_CHUNK, max(1, n)),),
                                compression='gzip', compression_opts=UNPACK_LEVEL)
        for s in range(0, n, BLOCK):
            e = min(s + BLOCK, n)
            chunk = src['molblock_bytes'][off[s]:off[e]].tobytes()
            base = off[s]
            mb[s:e] = np.array([chunk[off[i] - base:off[i + 1] - base].decode('utf-8')
                                for i in range(s, e)], dtype=object)
        _copy_charges(src, dst, UNPACK_LEVEL, shuffle=False)

    with h5py.File(src_path, 'r') as src, h5py.File(tmp, 'r') as dst:
        off = src['molblock_offsets'][:]
        n = off.size - 1
        for s in range(0, n, BLOCK):
            e = min(s + BLOCK, n)
            chunk = src['molblock_bytes'][off[s]:off[e]].tobytes()
            base = off[s]
            for i, x in enumerate(dst['molblocks'][s:e], start=s):
                if _as_bytes(x) != chunk[off[i] - base:off[i + 1] - base]:
                    raise RuntimeError(f'molblock mismatch at row {i}')
        _verify_charges(src, dst)
    os.replace(tmp, dst_path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['pack', 'unpack'])
    p.add_argument('--src', type=Path, required=True)
    p.add_argument('--dst', type=Path, required=True)
    p.add_argument('--level', type=int, default=9, help='gzip level for pack (default 9)')
    a = p.parse_args()

    if a.dst.exists():
        print(f'{a.dst} exists, skipping')
        return
    a.dst.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if a.mode == 'pack':
        pack(a.src, a.dst, a.level)
    else:
        unpack(a.src, a.dst)
    s_in, s_out = a.src.stat().st_size, a.dst.stat().st_size
    print(f'{a.mode} {a.src.name}: {s_in / 1e9:.3f} GB -> {s_out / 1e9:.3f} GB '
          f'({s_in / max(s_out, 1):.2f}x) in {time.time() - t:.0f}s, verified')


if __name__ == '__main__':
    sys.exit(main())
