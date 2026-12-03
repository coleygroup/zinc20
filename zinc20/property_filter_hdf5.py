"""property_filter_hdf5.py — Property analysis / filtering on relaxed molblocks (HDF5).

Post-processing companion to ``property_filter_smiles.py``.  Where ``040_property_filter_smiles.sh`` computed
properties from the ZINC20 **SMILES**, this script computes them directly from the
3D **molblocks** produced by ``relax_charges.py`` (150_relax_xtb.sh) (HDF5 ``/molblocks``).  The
molblock is treated as ground truth: its (charge-repaired, xTB-relaxed) structure —
including formal charges written as ``M  CHG`` lines — is exactly what was fed to
xTB, so the formal charge / MW / logP / QED / ring / element properties measured
here reflect the molecule that actually exists in the dataset.

Why this matters: a molecule whose SMILES protonation state had charge in
``{-1,0,+1}`` (and so passed ``040``) can have a *different* protonation state in its
SDF conformer (e.g. a tri-carboxylate repaired to ``-3``).  Re-filtering on the
molblock catches those.

The per-molecule property computation and the filter thresholds are imported from
``property_filter_smiles.py`` (``_logp_mol``, ``_qed_mol``, the PAINS/Brenk catalogs,
the adamantane pattern, the stats containers, and ``print_report``) so this script
stays byte-for-byte consistent with the ``040`` definitions.

Modes
-----
Filter / analyze one or more HDF5 files (SLURM array task)::

    python ./zinc20/property_filter_hdf5.py \\
        --hdf5-dir   /scratch/zinc20_xtb_.../hdf5 \\
        --out-dir    /scratch/zinc20_xtb_.../postfilter \\
        --task-id    $SLURM_ARRAY_TASK_ID --num-tasks 100 \\
        --num-workers 45 \\
        --allowed-charges -1,0,1 --max-ring-size 7 --max-rotatable-bonds 7 \\
        --exclude-elements Si,P,I --exclude-pains \\
        --max-mw 750 --max-logp 7.0 --min-qed 0.2 \\
        --output-hdf5

Merge per-task outputs into a single keep-IDs file + aggregate report::

    python ./zinc20/property_filter_hdf5.py \\
        --merge --out-dir /scratch/zinc20_xtb_.../postfilter \\
        --output /scratch/zinc20_xtb_.../property_keep_ids_postfilter.txt
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, rdMolDescriptors, Crippen, Descriptors  # noqa: F401 (parity w/ 040)

from zinc20.charge_repair import sanitize_with_repair
from zinc20.chunking import get_chunk

# Reuse the EXACT 040 property definitions + catalogs + reporting so thresholds and
# computations can never silently diverge between the SMILES and molblock paths.
from zinc20.property_filter_smiles import (
    _ADAMANTANE_PATTERN,
    _BRENK_CATALOG,
    _PAINS_CATALOG,
    _empty_stats,
    _logp_mol,
    _merge_stats,
    _qed_mol,
    normalize_zinc_id,
    print_report,
)

RDLogger.DisableLog('rdApp.*')

# Module-level molblock list for the current file. Populated in the parent process
# before Pool() so forked workers inherit it via copy-on-write (no pickling).
_MOLBLOCKS: list[str] = []


def _mute_rdkit() -> None:
    """Pool initializer: re-disable RDKit logging in each worker (defensive for
    spawn/forkserver start methods, where module-level state is not inherited)."""
    RDLogger.DisableLog('rdApp.*')


# ── Per-molecule analysis (mirrors property_filter_smiles._analyze_file body) ──

def _analyze_range(args: tuple) -> tuple[list[tuple[int, str]], dict, dict]:
    """Analyze molblocks in index range [start, end) of the global ``_MOLBLOCKS``.

    Returns (passing, stats, passing_stats) where ``passing`` is a list of
    (global_index, normalized_zinc_id) for molecules that survive every filter
    (empty when ``analyze_only`` is True).
    """
    start, end, fc = args

    analyze_only             = fc["analyze_only"]
    allowed_charges          = fc["allowed_charges"]            # set[int] | None
    max_ring_size            = fc["max_ring_size"]              # int | None
    max_rotatable            = fc["max_rotatable_bonds"]        # int | None
    exclude_elements         = fc["exclude_elements"]           # frozenset[str]
    exclude_pains            = fc["exclude_pains"]              # bool
    exclude_dundee           = fc["exclude_dundee"]             # bool
    max_mw                   = fc["max_mw"]                     # float | None
    max_logp_filter          = fc["max_logp"]                   # float | None
    min_logp_filter          = fc["min_logp"]                   # float | None
    min_qed_filter           = fc["min_qed"]                    # float | None

    stats = _empty_stats()
    passing_stats = _empty_stats()
    passing: list[tuple[int, str]] = []

    for idx in range(start, end):
        molblock = _MOLBLOCKS[idx]

        # Parse the molblock with sanitize=False, then run the shared charge-repair
        # path so the formal charge matches exactly what 150/120 interpret from the
        # SDF (this is the whole point — molblock as ground truth).
        raw = Chem.MolFromMolBlock(molblock, removeHs=False, sanitize=False)
        if raw is None:
            stats["parse_errors"] += 1
            continue
        mol, _repaired = sanitize_with_repair(raw)
        if mol is None:
            stats["parse_errors"] += 1
            continue

        zinc_id = normalize_zinc_id(mol.GetProp('_Name')) if mol.HasProp('_Name') else ''

        stats["total"] += 1

        # Adamantane substructure (always computed in 040).
        has_adamantane = mol.HasSubstructMatch(_ADAMANTANE_PATTERN)
        if has_adamantane:
            stats["has_adamantane"] += 1

        # Molecular weight (RDKit average).
        mw = Descriptors.MolWt(mol)
        mw_bin = round(mw / 10) * 10
        stats["mw_bins"][mw_bin] += 1
        stats["mw_sum"]    += mw
        stats["mw_sum_sq"] += mw * mw
        if mw < stats["mw_min"]:
            stats["mw_min"] = mw
        if mw > stats["mw_max"]:
            stats["mw_max"] = mw

        # Formal charge — ground truth from the (repaired) molblock.
        charge = Chem.GetFormalCharge(mol)
        stats["charge_dist"][charge] += 1

        # Elements present.
        elements_in_mol: set[str] = set()
        for atom in mol.GetAtoms():
            elements_in_mol.add(atom.GetSymbol())
        for elem in elements_in_mol:
            stats["element_counts"][elem] += 1
        if "Si" in elements_in_mol:
            stats["has_si"] += 1
        if "P" in elements_in_mol:
            stats["has_p"] += 1
        if "I" in elements_in_mol:
            stats["has_i"] += 1

        # Ring topology.
        ring_info = mol.GetRingInfo()
        rings = ring_info.AtomRings()
        max_ring = max((len(r) for r in rings), default=0)
        stats["max_ring_dist"][max_ring] += 1

        # Cyclopropane: 3-membered all-carbon rings.
        n_cyclopropane = 0
        for ring in rings:
            if len(ring) == 3 and all(
                mol.GetAtomWithIdx(i).GetAtomicNum() == 6 for i in ring
            ):
                n_cyclopropane += 1
        has_cyclopropane = n_cyclopropane > 0
        if has_cyclopropane:
            stats["has_cyclopropane"] += 1
        stats["cyclopropane_count_dist"][n_cyclopropane] += 1

        # Rotatable bonds.
        n_rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
        stats["rotatable_dist"][n_rot] += 1

        # LogP (Wildman-Crippen on standardized mol).
        logp = _logp_mol(mol)
        stats["logp_bins"][round(logp)] += 1
        stats["logp_sum"]    += logp
        stats["logp_sum_sq"] += logp * logp
        if logp < stats["logp_min"]:
            stats["logp_min"] = logp
        if logp > stats["logp_max"]:
            stats["logp_max"] = logp

        # QED (same standardisation path as logP).
        qed = _qed_mol(mol)
        rq = round(qed, 2)
        stats["qed_bins"][rq] += 1
        stats["qed_sum"]    += qed
        stats["qed_sum_sq"] += qed * qed
        if qed < stats["qed_min"]:
            stats["qed_min"] = qed
        if qed > stats["qed_max"]:
            stats["qed_max"] = qed

        # Structural alerts.
        has_pains  = _PAINS_CATALOG.HasMatch(mol)
        has_dundee = _BRENK_CATALOG.HasMatch(mol)
        if has_pains:
            stats["has_pains"] += 1
        if has_dundee:
            stats["has_dundee"] += 1
        if has_pains and has_dundee:
            stats["has_pains_and_dundee"] += 1

        # ── Filter check (skipped in analyze-only mode) ───────────────────────
        if analyze_only:
            continue

        if allowed_charges is not None and charge not in allowed_charges:
            continue
        if max_ring_size is not None and max_ring > max_ring_size:
            continue
        if max_rotatable is not None and n_rot > max_rotatable:
            continue
        if exclude_elements and (elements_in_mol & exclude_elements):
            continue
        if exclude_pains and has_pains:
            continue
        if exclude_dundee and has_dundee:
            continue
        if max_mw is not None and mw > max_mw:
            continue
        if max_logp_filter is not None and logp > max_logp_filter:
            continue
        if min_logp_filter is not None and logp < min_logp_filter:
            continue
        if min_qed_filter is not None and qed < min_qed_filter:
            continue

        # Passed every filter.
        passing.append((idx, zinc_id))
        passing_stats["total"] += 1
        passing_stats["charge_dist"][charge] += 1
        passing_stats["max_ring_dist"][max_ring] += 1
        passing_stats["rotatable_dist"][n_rot] += 1
        for elem in elements_in_mol:
            passing_stats["element_counts"][elem] += 1
        if "Si" in elements_in_mol:
            passing_stats["has_si"] += 1
        if "P" in elements_in_mol:
            passing_stats["has_p"] += 1
        if "I" in elements_in_mol:
            passing_stats["has_i"] += 1
        if has_cyclopropane:
            passing_stats["has_cyclopropane"] += 1
        if has_adamantane:
            passing_stats["has_adamantane"] += 1
        if has_pains:
            passing_stats["has_pains"] += 1
        if has_dundee:
            passing_stats["has_dundee"] += 1
        if has_pains and has_dundee:
            passing_stats["has_pains_and_dundee"] += 1
        passing_stats["cyclopropane_count_dist"][n_cyclopropane] += 1
        passing_stats["mw_bins"][mw_bin] += 1
        passing_stats["mw_sum"]    += mw
        passing_stats["mw_sum_sq"] += mw * mw
        if mw < passing_stats["mw_min"]:
            passing_stats["mw_min"] = mw
        if mw > passing_stats["mw_max"]:
            passing_stats["mw_max"] = mw
        passing_stats["logp_bins"][round(logp)] += 1
        passing_stats["logp_sum"]    += logp
        passing_stats["logp_sum_sq"] += logp * logp
        if logp < passing_stats["logp_min"]:
            passing_stats["logp_min"] = logp
        if logp > passing_stats["logp_max"]:
            passing_stats["logp_max"] = logp
        passing_stats["qed_bins"][rq] += 1
        passing_stats["qed_sum"]    += qed
        passing_stats["qed_sum_sq"] += qed * qed
        if qed < passing_stats["qed_min"]:
            passing_stats["qed_min"] = qed
        if qed > passing_stats["qed_max"]:
            passing_stats["qed_max"] = qed

    return passing, stats, passing_stats


# ── Per-file driver ────────────────────────────────────────────────────────────

def process_one_file(
    h5_path: Path,
    filter_config: dict,
    num_workers: int,
    out_hdf5_path: Path | None,
) -> tuple[list[str], dict, dict]:
    """Analyze (and optionally filter) one molblock_charges_*.h5 file.

    Returns (passing_zinc_ids, stats, passing_stats).  When ``out_hdf5_path`` is
    given and not analyze-only, a filtered HDF5 (same schema as 150) is written
    containing only the passing molecules.
    """
    global _MOLBLOCKS

    with h5py.File(h5_path, 'r') as f:
        # asstr() decodes the variable-length utf-8 strings to Python str.
        _MOLBLOCKS = list(f['molblocks'].asstr()[:])
    n = len(_MOLBLOCKS)
    print(f"  [{h5_path.name}] {n:,} molblocks loaded.", file=sys.stderr)

    # Contiguous index ranges, ~8 chunks per worker for load balance.
    n_chunks = max(1, num_workers * 8)
    chunk_size = max(1, -(-n // n_chunks))  # ceil
    ranges = [
        (s, min(s + chunk_size, n), filter_config)
        for s in range(0, n, chunk_size)
    ]

    agg = _empty_stats()
    agg_passing = _empty_stats()
    all_passing: list[tuple[int, str]] = []

    if num_workers <= 1:
        for r in ranges:
            passing, stats, passing_stats = _analyze_range(r)
            _merge_stats(agg, stats)
            _merge_stats(agg_passing, passing_stats)
            all_passing.extend(passing)
    else:
        from multiprocessing import Pool
        with Pool(num_workers, initializer=_mute_rdkit) as pool:
            for passing, stats, passing_stats in pool.imap_unordered(_analyze_range, ranges):
                _merge_stats(agg, stats)
                _merge_stats(agg_passing, passing_stats)
                all_passing.extend(passing)

    # Free the (large) molblock list before any HDF5 subsetting.
    if not (out_hdf5_path is not None and not filter_config["analyze_only"]):
        _MOLBLOCKS = []

    all_passing.sort(key=lambda t: t[0])
    passing_ids = [zid for _idx, zid in all_passing]

    # ── Optionally write a filtered HDF5 (same schema as 150) ─────────────────
    if out_hdf5_path is not None and not filter_config["analyze_only"]:
        keep_idx = np.array([idx for idx, _zid in all_passing], dtype=np.int64)
        _write_filtered_hdf5(h5_path, out_hdf5_path, keep_idx)
        _MOLBLOCKS = []

    return passing_ids, agg, agg_passing


def _write_filtered_hdf5(src_path: Path, dst_path: Path, keep_idx: np.ndarray) -> None:
    """Write a filtered copy of ``src_path`` containing only rows in ``keep_idx``.

    Schema matches relax_charges.write_hdf5 / zinc22 loader:
      /molblocks /charges /charges_lengths + attrs n_molecules, max_atoms.
    """
    if keep_idx.size == 0:
        print(f"  [{src_path.name}] 0 passing molecules — no filtered HDF5 written.",
              file=sys.stderr)
        return

    molblocks = [_MOLBLOCKS[i] for i in keep_idx.tolist()]
    with h5py.File(src_path, 'r') as f:
        charges = f['charges'][:][keep_idx]            # (k, max_atoms_src)
        lengths = f['charges_lengths'][:][keep_idx]    # (k,)

    # Re-tighten max_atoms to the filtered subset to save space.
    max_atoms = int(lengths.max()) if lengths.size else int(charges.shape[1])
    charges = charges[:, :max_atoms]
    k = len(molblocks)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dst_path, 'w') as f:
        dt = h5py.string_dtype(encoding='utf-8')
        ds = f.create_dataset('molblocks', (k,), dtype=dt,
                              compression='gzip', compression_opts=4)
        ds[:] = molblocks
        f.create_dataset('charges', data=charges.astype(np.float32),
                         compression='gzip', compression_opts=4,
                         chunks=(min(1000, k), max_atoms))
        f.create_dataset('charges_lengths', data=lengths.astype(np.int32))
        f.attrs['n_molecules'] = k
        f.attrs['max_atoms']   = max_atoms
    print(f"  [{src_path.name}] filtered HDF5 → {dst_path} ({k:,} molecules).",
          file=sys.stderr)


# ── Merge mode ───────────────────────────────────────────────────────────────

def run_merge(out_dir: Path, output_path: str | None) -> None:
    """Aggregate per-task stats pickles + concatenate per-task keep-IDs."""
    stat_files = sorted(out_dir.glob('stats_*.pkl'))
    if not stat_files:
        print(f"[merge] no stats_*.pkl found in {out_dir}", file=sys.stderr)
        return

    agg = _empty_stats()
    agg_passing = _empty_stats()
    for sf in stat_files:
        with open(sf, 'rb') as fh:
            d = pickle.load(fh)
        _merge_stats(agg, d['pre'])
        _merge_stats(agg_passing, d['passing'])

    print_report(agg, label="Post-relaxation Property Report (molblock ground truth) — PRE-filter")
    if agg_passing["total"] > 0:
        print_report(agg_passing, label="Post-relaxation Property Report — POST-filter (kept)")

    print(f"\n[merge] pre-filter molecules : {agg['total']:,}", file=sys.stderr)
    print(f"[merge] kept (passing)       : {agg_passing['total']:,}", file=sys.stderr)
    if agg['total']:
        removed = agg['total'] - agg_passing['total']
        print(f"[merge] removed              : {removed:,} "
              f"({100 * removed / agg['total']:.4f}%)", file=sys.stderr)

    if output_path:
        keep_files = sorted(out_dir.glob('keep_ids_*.txt'))
        n_written = 0
        with open(output_path, 'w') as out:
            for kf in keep_files:
                with open(kf) as fh:
                    for line in fh:
                        if line.strip():
                            out.write(line if line.endswith('\n') else line + '\n')
                            n_written += 1
        print(f"[merge] wrote {n_written:,} keep-IDs → {output_path}", file=sys.stderr)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Property analysis / filtering on relaxed molblocks (HDF5), "
                    "using the molblock as ground truth.")
    parser.add_argument('--hdf5-dir', default=None,
                        help="Directory of molblock_charges_*.h5 files (from 150).")
    parser.add_argument('--hdf5-list', default=None,
                        help="Text file of HDF5 paths, one per line (alternative to --hdf5-dir).")
    parser.add_argument('--out-dir', required=True,
                        help="Output directory for per-task keep-IDs, stats pickles, "
                             "and (optionally) filtered HDF5 files.")
    parser.add_argument('--task-id', type=int, default=0,
                        help="0-indexed SLURM array task ID.")
    parser.add_argument('--num-tasks', type=int, default=1,
                        help="Total number of SLURM array tasks.")
    parser.add_argument('--num-workers', '-j', type=int, default=1,
                        help="Parallel worker processes (default: 1).")
    parser.add_argument('--analyze-only', action='store_true',
                        help="Print statistics only; do not write keep-IDs / filtered HDF5.")
    parser.add_argument('--output-hdf5', action='store_true',
                        help="Also write a filtered HDF5 per input file (passing molecules only).")
    parser.add_argument('--merge', action='store_true',
                        help="Merge mode: aggregate per-task stats + concatenate keep-IDs "
                             "into --output. Run after all array tasks finish.")
    parser.add_argument('--output', default=None,
                        help="(merge mode) Final concatenated keep-IDs file.")
    # Filter criteria (mirror 040_property_filter_smiles.sh).
    parser.add_argument('--allowed-charges', default=None,
                        help="Comma-separated allowed formal charges, e.g. -1,0,1.")
    parser.add_argument('--max-ring-size', type=int, default=None)
    parser.add_argument('--max-rotatable-bonds', type=int, default=None)
    parser.add_argument('--exclude-elements', default=None,
                        help="Comma-separated element symbols to exclude, e.g. Si,P,I.")
    parser.add_argument('--exclude-pains', action='store_true')
    parser.add_argument('--exclude-dundee', action='store_true')
    parser.add_argument('--max-mw', type=float, default=None, metavar='MW')
    parser.add_argument('--max-logp', type=float, default=None, metavar='LOGP')
    parser.add_argument('--min-logp', type=float, default=None, metavar='LOGP')
    parser.add_argument('--min-qed', type=float, default=None, metavar='QED')
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    if args.merge:
        run_merge(out_dir, args.output)
        return

    if not args.analyze_only and not args.output_hdf5:
        # Still fine: we always write keep-IDs in filter mode. Just inform_.
        pass

    # Resolve the HDF5 file list.
    if args.hdf5_list:
        with open(args.hdf5_list) as fh:
            all_files = [line.strip() for line in fh if line.strip()]
    elif args.hdf5_dir:
        all_files = [str(p) for p in sorted(Path(args.hdf5_dir).glob('*.h5'))]
    else:
        parser.error("provide --hdf5-dir or --hdf5-list (or use --merge).")

    if not all_files:
        print("No HDF5 files found.", file=sys.stderr)
        sys.exit(0)

    my_files = get_chunk(all_files, args.task_id, args.num_tasks)
    if not my_files:
        print(f"Task {args.task_id}: empty chunk (N={len(all_files)}, "
              f"num_tasks={args.num_tasks}) — exiting.", file=sys.stderr)
        sys.exit(0)

    # Parse filter criteria (identical semantics to property_filter_smiles.main).
    allowed_charges: set[int] | None = None
    if args.allowed_charges:
        allowed_charges = {int(c.strip()) for c in args.allowed_charges.split(',')}
    exclude_elements: frozenset[str] = frozenset()
    if args.exclude_elements:
        exclude_elements = frozenset(e.strip() for e in args.exclude_elements.split(','))

    filter_config = {
        "analyze_only":             args.analyze_only,
        "allowed_charges":          allowed_charges,
        "max_ring_size":            args.max_ring_size,
        "max_rotatable_bonds":      args.max_rotatable_bonds,
        "exclude_elements":         exclude_elements,
        "exclude_pains":            args.exclude_pains,
        "exclude_dundee":           args.exclude_dundee,
        "max_mw":                   args.max_mw,
        "max_logp":                 args.max_logp,
        "min_logp":                 args.min_logp,
        "min_qed":                  args.min_qed,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    filtered_hdf5_dir = out_dir / 'hdf5'

    print(f"Task {args.task_id}/{args.num_tasks}: {len(my_files)} HDF5 file(s).",
          file=sys.stderr)
    print(f"Mode: {'analyze-only' if args.analyze_only else 'filter'} | "
          f"workers={args.num_workers} | output-hdf5={args.output_hdf5}",
          file=sys.stderr)
    if not args.analyze_only:
        print(f"  allowed_charges={sorted(allowed_charges) if allowed_charges else None} "
              f"max_ring={args.max_ring_size} max_rot={args.max_rotatable_bonds} "
              f"excl_elem={sorted(exclude_elements) if exclude_elements else None} "
              f"pains={args.exclude_pains} dundee={args.exclude_dundee} "
              f"max_mw={args.max_mw} max_logp={args.max_logp} "
              f"min_logp={args.min_logp} min_qed={args.min_qed}", file=sys.stderr)

    task_pre = _empty_stats()
    task_passing = _empty_stats()
    task_keep_ids: list[str] = []

    for h5_path in my_files:
        h5_path = Path(h5_path)
        out_hdf5_path = (filtered_hdf5_dir / h5_path.name) if args.output_hdf5 else None
        passing_ids, stats, passing_stats = process_one_file(
            h5_path, filter_config, args.num_workers, out_hdf5_path,
        )
        _merge_stats(task_pre, stats)
        _merge_stats(task_passing, passing_stats)
        task_keep_ids.extend(passing_ids)

    # Per-task report.
    print_report(task_pre,
                 label=f"Task {args.task_id}: PRE-filter (molblock ground truth)")
    if not args.analyze_only and task_passing["total"] > 0:
        print_report(task_passing, label=f"Task {args.task_id}: POST-filter (kept)")

    # Persist per-task keep-IDs and stats for the merge step.
    if not args.analyze_only:
        keep_path = out_dir / f'keep_ids_{args.task_id:03d}.txt'
        with open(keep_path, 'w') as fh:
            if task_keep_ids:
                fh.write('\n'.join(task_keep_ids) + '\n')
        print(f"Task {args.task_id}: wrote {len(task_keep_ids):,} keep-IDs → {keep_path}",
              file=sys.stderr)

    stats_path = out_dir / f'stats_{args.task_id:03d}.pkl'
    with open(stats_path, 'wb') as fh:
        pickle.dump({'pre': task_pre, 'passing': task_passing}, fh,
                    protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Task {args.task_id}: wrote stats → {stats_path}", file=sys.stderr)


if __name__ == '__main__':
    main()
