"""
relax_charges.py — GFN2-xTB charges for ZINC20 filtered SDFs.

Reads a manifest file (one SDF path per line, built by 140_build_relax_manifest.sh),
assigns a chunk of files to each SLURM array task using the task-id / num-tasks
pair, pre-loads all molecules from those files, and computes GFN2-xTB partial
charges (single-point or with geometry optimisation) in parallel.

With ``--smiles-dir`` (the published pipeline), bond orders and formal charges
of every SDF conformer are copied from the ZINC20 reference SMILES and validated
(``zinc20.template_repair``) before xTB, so xTB always runs with the correct
total charge.  Without it, charges are inferred from explicit valence only
(``zinc20.charge_repair``), which mis-assigns molecules whose SDF lost S=O / P=O
/ N-oxide ring bond orders.

Molecules are sent to the spawn Pool as (zinc_id, mol) pairs: RDKit's default
pickling drops the ``_Name`` property, so the ID is carried separately and set
again inside the worker.  Every output molblock therefore has the ZINC ID on its
title line, and failed_zinc_ids.txt lists real IDs.

Results are written to a per-task HDF5 file.  Pickle checkpoints are saved
every CHKPT_PERIOD molecules so that preempted jobs can resume without loss.

HDF5 schema (identical to zinc22/zinc/hdf5.py for loader compatibility):
  /molblocks        variable-length UTF-8 strings  (gzip-4)
  /charges          float32 (n_mol, max_atoms) padded  (gzip-4)
  /charges_lengths  int32 (n_mol,) — actual atom count per molecule
  attrs: n_molecules, max_atoms

Usage (local, single task):
    python -m zinc20.relax_charges \\
        --manifest   sdf_manifest.txt \\
        --save-dir   /scratch/zinc20_xtb \\
        --smiles-dir /scratch/zinc20/smis \\
        --task-id 0 --num-tasks 100 \\
        --num-workers 4 --resume --optimize

SLURM array: see 150_relax_xtb.sh.
"""

import argparse
import os
import sys
import time
import pickle
from functools import partial
from multiprocessing import Pool, set_start_method
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

from rdkit import Chem

from shepherd_score.conformer_generation import (
    optimize_conformer_with_xtb,
    charges_from_single_point_conformer_with_xtb,
)

from zinc20.build_zinc_id_index import normalize_zinc_id
from zinc20.charge_repair import sanitize_with_repair
from zinc20.chunking import get_chunk, read_lines
from zinc20.template_repair import load_tranche_smiles, repair_from_template, tranche_charge


# ── Constants ─────────────────────────────────────────────────────────────────
TMPDIR       = os.environ['TMPDIR']
CHKPT_PERIOD = 2000


# ── xTB worker functions (module-level for pickle-ability with spawn) ─────────

def _single_point(rdmol: Chem.Mol):
    """Single-point GFN2-xTB charges. Returns (molblock, charges) or None."""
    try:
        charges = charges_from_single_point_conformer_with_xtb(
            rdmol, solvent='water',
            charge=Chem.GetFormalCharge(rdmol),
            num_cores=1, temp_dir=TMPDIR,
        )
        return Chem.MolToMolBlock(rdmol), charges
    except Exception:
        return None


def _optimize(rdmol: Chem.Mol):
    """GFN2-xTB geometry optimisation + charges. Returns (molblock, charges) or None."""
    if rdmol is None:
        return None
    try:
        mol, _, charges = optimize_conformer_with_xtb(
            rdmol, solvent='water',
            charge=Chem.GetFormalCharge(rdmol),
            num_cores=1, temp_dir=TMPDIR,
        )
        # xTB may return a mol without copying _Name; MolToMolBlock then has a blank title line
        # and downstream ID dumps / reuse break. Preserve the input ZINC id.
        if rdmol.HasProp('_Name') and mol is not None:
            mol.SetProp('_Name', rdmol.GetProp('_Name'))
        return Chem.MolToMolBlock(mol), charges
    except Exception:
        return None


def _process_worker(item: tuple, optimize: bool = False):
    """
    Multiprocessing worker: run xTB on one (mol_name, mol) pair.

    The name travels next to the mol because RDKit pickling drops ``_Name``
    under the spawn start method; it is set again here so the output molblock
    carries the ZINC ID on its title line.

    Returns ((molblock, charges), mol_name) on success, or (None, mol_name).
    """
    mol_name, mol = item
    try:
        if mol is None:
            return None, mol_name
        mol.SetProp('_Name', mol_name)
        out = _optimize(mol) if optimize else _single_point(mol)
        return out, mol_name  # out may be None if xTB failed
    except Exception:
        return None, mol_name


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _ckpt_path(chkpt_dir: Path, task_id: int, molec_num: int) -> Path:
    return chkpt_dir / f'chkpt_{task_id}_{molec_num}.pkl'


def load_checkpoint(save_dir: Path, task_id: int):
    """
    Return (mol_blocks_and_charges, start_idx) from the latest checkpoint,
    or ([], 0) if none exists.
    """
    chkpt_dir = save_dir / 'chkpts'
    if not chkpt_dir.exists():
        return [], 0

    candidates = list(chkpt_dir.glob(f'chkpt_{task_id}_*.pkl'))
    if not candidates:
        return [], 0

    nums = []
    for f in candidates:
        try:
            nums.append((int(f.stem.split('_')[-1]), f))
        except ValueError:
            continue
    if not nums:
        return [], 0

    latest_num, latest_file = max(nums, key=lambda x: x[0])
    print(f'Checkpoint found at molecule {latest_num}: {latest_file}')
    with open(latest_file, 'rb') as fh:
        data = list(pickle.load(fh))
    print(f'Resuming from molecule {latest_num} ({len(data)} already processed).')
    return data, latest_num


def save_checkpoint(
    data: list, save_dir: Path, task_id: int, molec_num: int
) -> None:
    """Save checkpoint, removing the previous one to save disk space."""
    chkpt_dir = save_dir / 'chkpts'
    path = _ckpt_path(chkpt_dir, task_id, molec_num)
    with open(path, 'wb') as fh:
        pickle.dump(tuple(data), fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'Checkpoint → {path}')
    prev = _ckpt_path(chkpt_dir, task_id, molec_num - CHKPT_PERIOD)
    if prev.exists():
        prev.unlink()


# ── HDF5 writer ───────────────────────────────────────────────────────────────

def write_hdf5(data: list, out_path: Path) -> None:
    """
    Write a list of (molblock, charges) tuples to HDF5.

    Schema matches zinc22/zinc/hdf5.py for loader compatibility:
      /molblocks        variable-length UTF-8, gzip-4
      /charges          float32 (n_mol, max_atoms) padded, gzip-4
      /charges_lengths  int32 (n_mol,)
      attrs: n_molecules, max_atoms
    """
    n = len(data)
    molblocks    = [item[0] for item in data]
    charges_list = [item[1] for item in data]
    max_atoms    = max(len(c) for c in charges_list)
    lengths      = np.array([len(c) for c in charges_list], dtype=np.int32)

    charges_arr = np.zeros((n, max_atoms), dtype=np.float32)
    for i, c in enumerate(charges_list):
        charges_arr[i, :len(c)] = c

    with h5py.File(out_path, 'w') as f:
        dt = h5py.string_dtype(encoding='utf-8')
        ds = f.create_dataset('molblocks', (n,), dtype=dt,
                              compression='gzip', compression_opts=4)
        ds[:] = molblocks
        f.create_dataset(
            'charges', data=charges_arr,
            compression='gzip', compression_opts=4,
            chunks=(min(1000, n), max_atoms),
        )
        f.create_dataset('charges_lengths', data=lengths)
        f.attrs['n_molecules'] = n
        f.attrs['max_atoms']   = max_atoms

    size_gb = out_path.stat().st_size / 1024 ** 3
    print(f'HDF5 written → {out_path}  ({n:,} molecules, {size_gb:.2f} GB)')


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='GFN2-xTB partial charges for ZINC20 filtered SDF files.')
    parser.add_argument('--manifest', required=True,
                        help='Text file listing SDF paths, one per line '
                             '(output of 140_build_relax_manifest.sh).')
    parser.add_argument('--save-dir', required=True,
                        help='Output directory.  Subdirs chkpts/ and hdf5/ '
                             'are created automatically.')
    parser.add_argument('--task-id',     type=int, required=True,
                        help='0-indexed SLURM array task ID.')
    parser.add_argument('--num-tasks',   type=int, required=True,
                        help='Total number of SLURM array tasks.')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='Parallel xTB workers (default: os.cpu_count()-1).')
    parser.add_argument('--optimize',    action='store_true',
                        help='Full GFN2-xTB geometry optimisation (slower). '
                             'Default: single-point charges only.')
    parser.add_argument('--resume',      action='store_true',
                        help='Resume from latest checkpoint if available.')
    parser.add_argument('--exclude-ids', default=None,
                        help='Path to a text file of ZINC IDs (one per line) to exclude '
                             'from training — typically the test set produced by '
                             '120_sample_test_set.sh.  Molecules whose _Name property '
                             'matches any listed ID are silently dropped before xTB '
                             'processing.')
    parser.add_argument('--smiles-dir', default=None,
                        help='ZINC20 smis/ root (XX/YYYY/XXYYYY.smi).  When given, bond '
                             'orders / charges are copied from the ZINC SMILES with '
                             'template_repair (tranche from the SDF basename) instead of '
                             'the valence-only sanitize_with_repair; molecules the '
                             'template repair rejects are counted as failures.')
    args = parser.parse_args()
    print(args)

    save_dir    = Path(args.save_dir)
    task_id     = args.task_id
    num_tasks   = args.num_tasks
    optimize    = args.optimize
    num_workers = args.num_workers or max(1, (os.cpu_count() or 2) - 1)

    # ── Load test-set exclusion IDs ────────────────────────────────────────
    exclude_ids: frozenset = frozenset()
    if args.exclude_ids:
        excl_path = Path(args.exclude_ids)
        if not excl_path.exists():
            # A missing test-set list would silently leak test molecules into training.
            sys.exit(f'[ERROR] --exclude-ids file not found: {excl_path}')
        else:
            with open(excl_path) as fh:
                exclude_ids = frozenset(normalize_zinc_id(line.strip())
                                        for line in fh if line.strip())
            print(f'Exclusion list: {len(exclude_ids):,} IDs loaded from {excl_path}')

    # ── Directory setup ────────────────────────────────────────────────────
    (save_dir / 'chkpts').mkdir(parents=True, exist_ok=True)
    (save_dir / 'hdf5').mkdir(parents=True, exist_ok=True)
    (save_dir / 'failed_zinc_ids.txt').touch(exist_ok=True)

    # ── Skip if already completed ──────────────────────────────────────────
    out_hdf5 = save_dir / 'hdf5' / f'molblock_charges_{task_id:03d}.h5'
    if out_hdf5.exists():
        print(f'Output already exists — nothing to do: {out_hdf5}')
        sys.exit(0)

    # ── Assign SDF files to this task ──────────────────────────────────────
    all_files = read_lines(args.manifest)
    my_files  = get_chunk(all_files, task_id, num_tasks)
    if not my_files:
        print(f'Task {task_id}: empty chunk (N={len(all_files)}, '
              f'num_tasks={num_tasks}) — exiting.')
        sys.exit(0)

    print(f'Task {task_id}/{num_tasks}: {len(my_files)} SDF file(s) assigned.')
    if optimize:
        print('Mode: GFN2-xTB geometry optimisation + charges')
    else:
        print('Mode: GFN2-xTB single-point charges')

    # ── Load all molecules from assigned files ─────────────────────────────
    # Must happen before set_start_method so the data is in the parent process.
    #
    # SDFs are read with sanitize=False so that sanitize_with_repair() can
    # recover missing formal charges (see zinc20/charge_repair.py).  This is
    # essential for the anion (M-tranche) subset, where OpenBabel-generated
    # SDFs frequently omit ``M  CHG`` annotations for carboxylate / phenoxide
    # O atoms.  Without the repair, Chem.GetFormalCharge(mol) would return 0
    # and xTB would be run with the wrong total charge for every anion.
    t0 = time.time()
    print('Loading molecules...')
    mol_data = []
    n_excluded = 0
    n_failed   = 0
    n_repaired = 0
    for sdf_path in my_files:
        suppl = Chem.SDMolSupplier(sdf_path, removeHs=False, sanitize=False)
        ref, expected_q = {}, None
        if args.smiles_dir:
            # SDF basenames start with the 6-letter tranche (e.g. CDADRM.xaa...).
            tranche = os.path.basename(sdf_path)[:6]
            expected_q = tranche_charge(tranche)
            names = {normalize_zinc_id(m.GetProp('_Name').strip()) for m in suppl if m is not None}
            ref = load_tranche_smiles(args.smiles_dir, tranche, names)
            if names and not ref:
                # load_tranche_smiles returns {} for a missing .smi file, which would
                # turn every molecule in this SDF into a silent failure.
                sys.exit(f'[ERROR] no reference SMILES for tranche {tranche} '
                         f'under {args.smiles_dir} (needed by {sdf_path})')
        for raw in suppl:
            if raw is None:
                mol_data.append(('', None))
                n_failed += 1
                continue
            raw_name = raw.GetProp('_Name').strip() if raw.HasProp('_Name') else ''
            mol_name = normalize_zinc_id(raw_name) if raw_name else ''
            if exclude_ids and mol_name and mol_name in exclude_ids:
                n_excluded += 1
                continue
            if args.smiles_dir:
                smi = ref.get(mol_name)
                mol, outcome = repair_from_template(raw, smi, expected_q)
                repaired = outcome == 'template'
            else:
                mol, repaired = sanitize_with_repair(raw)
            if mol is None:
                mol_data.append((mol_name, None))
                n_failed += 1
                continue
            if repaired:
                n_repaired += 1
            mol_data.append((mol_name, mol))
    total_mols = len(mol_data)
    if n_excluded:
        print(f'Excluded {n_excluded:,} test-set molecules (--exclude-ids).')
    if n_failed:
        print(f'Sanitization failures: {n_failed:,} '
              '(passed to xTB as None — will be counted as failures).')
    if args.smiles_dir:
        print(f'Template-repaired: {n_repaired:,} molecules '
              '(bond orders / charges from the ZINC SMILES).')
    else:
        print(f'Charge-repaired: {n_repaired:,} molecules '
              '(missing M CHG annotations inferred from valence).')
    print(f'Loaded {total_mols:,} molecules in {time.time() - t0:.1f}s.')

    # ── Spawn is required for xTB (fork / forkserver will hang) ───────────
    set_start_method('spawn', force=True)

    # ── Resume from checkpoint ─────────────────────────────────────────────
    if args.resume:
        mol_blocks_and_charges, start_idx = load_checkpoint(save_dir, task_id)
    else:
        mol_blocks_and_charges, start_idx = [], 0

    to_process = mol_data[start_idx:]
    print(f'Processing {len(to_process):,} molecules '
          f'(first {start_idx:,} skipped via checkpoint).')

    # ── Parallel xTB processing ────────────────────────────────────────────
    failed_ids: list[str] = []
    worker_fn  = partial(_process_worker, optimize=optimize)
    chunksize  = 1000 if optimize else 10_000

    with Pool(processes=num_workers) as pool:
        results = pool.imap(worker_fn, to_process, chunksize=chunksize)
        for i, (out, mol_name) in enumerate(
            tqdm(
                results,
                desc=f'Task {task_id}',
                total=len(to_process),
                miniters=max(1, total_mols // 1000),
                mininterval=480,
            ),
            start=start_idx,
        ):
            if out is None:
                if mol_name:
                    failed_ids.append(mol_name)
                continue

            mol_blocks_and_charges.append(out)

            # Periodic checkpoint (deletes previous one)
            if i != 0 and (i + 1) % CHKPT_PERIOD == 0:
                save_checkpoint(mol_blocks_and_charges, save_dir, task_id, i + 1)
                if failed_ids:
                    with open(save_dir / 'failed_zinc_ids.txt', 'a') as fh:
                        fh.write('\n'.join(failed_ids) + '\n')
                    failed_ids = []

    elapsed_h = (time.time() - t0) / 3600
    print(
        f'Finished {total_mols:,} molecules in {elapsed_h:.2f}h. '
        f'{len(mol_blocks_and_charges):,} succeeded.'
    )

    # Flush remaining failed IDs
    if failed_ids:
        with open(save_dir / 'failed_zinc_ids.txt', 'a') as fh:
            fh.write('\n'.join(failed_ids) + '\n')

    # ── Write final HDF5 ──────────────────────────────────────────────────
    if mol_blocks_and_charges:
        write_hdf5(mol_blocks_and_charges, out_hdf5)
    else:
        print(f'[WARN] Task {task_id}: no successful results — no HDF5 written.')

    # Clean up the final checkpoint (data now in HDF5)
    final_ckpt_num = total_mols - (total_mols % CHKPT_PERIOD)
    if final_ckpt_num > 0:
        p = _ckpt_path(save_dir / 'chkpts', task_id, final_ckpt_num)
        if p.exists():
            p.unlink()
