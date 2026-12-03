"""
sample_test_set.py — Charge-stratified random test set from ZINC20 filtered SDFs.

Streams post-filter SDF files and builds a representative test set using
charge-stratified reservoir sampling.

Sampling strategy
-----------------
The model is conditioned on formal charge. The test set should therefore:

  1. Mirror the **true property distribution** for non-conditioned properties
     (MW, logP, etc.) — so aggregate test metrics reflect real-world performance.
  2. **Guarantee a minimum count per charge class** (-1, 0, +1) so that per-charge
     metrics are statistically reliable despite the heavy class imbalance (77%
     neutral, 18% cation, 5% anion in the full dataset).

Algorithm
---------
Two parallel reservoirs are maintained during a single streaming pass:

  a) Three *per-charge* reservoirs, each capped at ``min_per_charge`` (default 150).
     These guarantee at least that many molecules per charge class.

  b) One *combined* reservoir capped at ``target_n - 3 * min_per_charge`` (default
     550).  This is filled uniformly at random across all charge classes and
     therefore naturally follows the true charge prior.

Final output: per-charge guarantees + deduplicated combined fill, shuffled.
Typical composition with defaults: ~150 anions, ~150 cations, ~700 neutrals.

The .sdf output is accompanied by a sibling .ids.txt file (ZINC IDs, one per line)
to serve as an exclusion list for the training pipeline.

Usage (quick local test — scan 500 files, charge-stratified):
    python -m zinc20.sample_test_set \\
        --sdf-dir /scratch/zinc20_filtered_sdfs \\
        --output  test_set/test_1000.sdf \\
        --n-samples 1000 \\
        --max-files 500

Usage (full scan — all files, template charge repair):
    python -m zinc20.sample_test_set \\
        --sdf-dir    /scratch/zinc20_filtered_sdfs \\
        --smiles-dir /scratch/zinc20/smis \\
        --output     test_set/test_1000.sdf
"""

import argparse
import gzip
import math
import os
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Descriptors

from zinc20.build_zinc_id_index import normalize_zinc_id
from zinc20.charge_repair import sanitize_with_repair
from zinc20.template_repair import load_tranche_smiles, repair_from_template, tranche_charge


# ── Tranche charge classification ─────────────────────────────────────────────

# ZINC20 tranche codes are 6 uppercase letters.  Position 5 (0-indexed) encodes
# the protonation / charge state: M = anion (-1), N = neutral (0), O = cation (+1).
_TRANCHE_RE = re.compile(r'^([A-Z]{6})')
_TRANCHE_CHARGE = {'M': -1, 'N': 0, 'O': 1}


def _file_charge_class(path: str) -> int | None:
    """Extract charge class from the 6-char ZINC20 tranche code in the SDF basename.

    Returns -1 / 0 / +1 for M / N / O tranches, or None if unrecognised.
    """
    m = _TRANCHE_RE.match(Path(path).name)
    if not m:
        return None
    return _TRANCHE_CHARGE.get(m.group(1)[5])


# ── SDF streaming ─────────────────────────────────────────────────────────────

def _iter_sdf(path: str, smiles_dir: str | None = None):
    """Yield (mol, repaired) pairs from an .sdf or .sdf.gz file.

    Reads with removeHs=False so explicit hydrogens (and 3D geometry) are
    preserved in the stored molblocks.

    With ``smiles_dir`` (the ZINC20 ``smis/`` root), bond orders and formal
    charges are copied from the ZINC reference SMILES with
    :func:`zinc20.template_repair.repair_from_template`, exactly as
    ``relax_charges.py --smiles-dir`` does for the training set, so test and
    training molecules get the same structure assignment.  Molecules the
    template repair rejects are yielded as None.

    Without it, :func:`zinc20.charge_repair.sanitize_with_repair` infers
    missing formal charges from explicit valence only.

    Yields
    ------
    (mol_or_None, repaired: bool)
        mol is None for molecules that fail sanitization / validation.
        repaired is True when the structure was changed by the repair.
    """
    opener = gzip.open(path, 'rb') if path.endswith('.gz') else open(path, 'rb')
    with opener as fh:
        raws = list(Chem.ForwardSDMolSupplier(fh, removeHs=False, sanitize=False))

    ref, expected_q = {}, None
    if smiles_dir:
        # SDF basenames start with the 6-letter tranche (e.g. CDADRM.xaa...).
        tranche = os.path.basename(path)[:6]
        expected_q = tranche_charge(tranche)
        names = {normalize_zinc_id(m.GetProp('_Name').strip())
                 for m in raws if m is not None and m.HasProp('_Name')}
        ref = load_tranche_smiles(smiles_dir, tranche, names)
        if names and not ref:
            raise FileNotFoundError(
                f'no reference SMILES for tranche {tranche} under {smiles_dir}')

    for raw_mol in raws:
        if raw_mol is None:
            yield None, False
            continue
        raw_name = raw_mol.GetProp('_Name').strip() if raw_mol.HasProp('_Name') else ''
        name = normalize_zinc_id(raw_name) if raw_name else ''
        if smiles_dir:
            mol, outcome = repair_from_template(raw_mol, ref.get(name), expected_q)
            repaired = outcome == 'template'
        else:
            mol, repaired = sanitize_with_repair(raw_mol)
        if mol is not None and name:
            mol.SetProp('_Name', name)
        yield mol, repaired


# ── Reservoir helpers ─────────────────────────────────────────────────────────

def _reservoir_insert(reservoir: list, capacity: int, count: int,
                      item, rng: random.Random) -> None:
    """Vitter's Algorithm R: insert ``item`` into a reservoir of at most
    ``capacity`` slots in-place.  ``count`` is the 1-based index of this item
    in the stream."""
    if len(reservoir) < capacity:
        reservoir.append(item)
    else:
        j = rng.randint(0, count - 1)
        if j < capacity:
            reservoir[j] = item


def _clamp_charge(charge: int) -> int:
    """Clamp formal charge to {-1, 0, +1}."""
    return max(-1, min(1, charge))


def _parse_sdf_file_worker(
    sdf_path: str,
    smiles_dir: str | None = None,
) -> tuple[list[tuple[str, str, int]], int, int, str | None]:
    """Parse one SDF off-process; used by :func:`reservoir_sample` when
    ``parse_workers`` > 1.

    Returns
    -------
    entries
        (molblock, zinc_id, clamped_charge) per successfully sanitized molecule.
    n_failed
        Molecules that failed parse / sanitize (``mol is None`` in :func:`_iter_sdf`).
    n_repaired
        Molecules for which ``sanitize_with_repair`` inferred charge / valence.
    error
        If non-``None``, the whole-file error string (same as serial ``[WARN]`` path).
    """
    entries: list[tuple[str, str, int]] = []
    n_failed = 0
    n_repaired = 0
    try:
        for mol, repaired in _iter_sdf(sdf_path, smiles_dir):
            if mol is None:
                n_failed += 1
                continue
            if repaired:
                n_repaired += 1
            charge = _clamp_charge(Chem.GetFormalCharge(mol))
            zinc_id = mol.GetProp('_Name') if mol.HasProp('_Name') else ''
            entries.append((Chem.MolToMolBlock(mol), zinc_id, charge))
    except Exception as exc:
        return [], 0, 0, str(exc)
    return entries, n_failed, n_repaired, None


# ── Charge-stratified file selection ──────────────────────────────────────────

def _stratified_file_list(all_files: list, max_files: int | None,
                          seed: int) -> tuple[list, dict]:
    """Return a charge-stratified, shuffled, round-robin interleaved file list.

    Files are grouped by the tranche charge code (M/N/O in position 5 of the
    6-char tranche prefix).  Each group is shuffled independently.  When
    ``max_files`` is set, up to ``ceil(max_files / 3)`` files are taken from
    each group before interleaving; otherwise all files from all groups are
    interleaved.  Unrecognised files are appended after the interleaved list.

    Returns
    -------
    (file_list, counts_by_class)
        file_list       : ordered list of SDF paths to stream
        counts_by_class : dict mapping charge class (-1/0/+1/None) to file count
    """
    groups: dict[int | None, list] = defaultdict(list)
    for f in all_files:
        groups[_file_charge_class(f)].append(f)

    rng = random.Random(seed)
    for lst in groups.values():
        rng.shuffle(lst)

    if max_files is not None and max_files < len(all_files):
        per_class = math.ceil(max_files / 3)
        slices = [groups[c][:per_class] for c in (-1, 0, 1)]
    else:
        slices = [groups[c] for c in (-1, 0, 1)]

    # Round-robin interleave across the three charge classes
    interleaved: list = []
    iters = [iter(s) for s in slices]
    while iters:
        remaining_iters = []
        for it in iters:
            try:
                interleaved.append(next(it))
                remaining_iters.append(it)
            except StopIteration:
                pass
        iters = remaining_iters

    # Unclassified files go at the end (or are trimmed if over budget)
    unclassified = groups[None]
    if max_files is not None:
        budget = max_files - len(interleaved)
        combined = interleaved + unclassified[:max(0, budget)]
    else:
        combined = interleaved + unclassified

    counts = {c: len(groups[c]) for c in (-1, 0, 1, None)}
    return combined, counts


# ── Reservoir sampling ────────────────────────────────────────────────────────

def reservoir_sample(sdf_files: list, target_n: int, min_per_charge: int,
                     seed: int, parse_workers: int = 1,
                     smiles_dir: str | None = None) -> list:
    """Charge-stratified reservoir sampling across SDF files.

    Maintains:
      - Three per-charge reservoirs (charge in {-1, 0, +1}), each capped at
        ``min_per_charge``.  These guarantee coverage of each charge class.
      - One combined reservoir capped at ``target_n - 3 * min_per_charge``,
        filled uniformly at random across all charges (follows true charge prior).

    Each reservoir entry is a (molblock: str, zinc_id: str) tuple.

    When ``parse_workers`` > 1, SDF parsing runs in child processes while a single
    parent thread applies reservoir updates in strict ``sdf_files`` order, so the
    sample distribution matches the fully serial pipeline for the same seed.

    Parameters
    ----------
    sdf_files      : list[str]  Ordered list of SDF (or .sdf.gz) paths to stream.
    target_n       : int        Desired total molecules in the output.
    min_per_charge : int        Minimum molecules guaranteed per charge class.
    seed           : int        Random seed for reproducibility.
    parse_workers  : int        If > 1, number of worker processes for parsing.
    smiles_dir     : str|None   ZINC20 smis/ root; enables template repair.

    Returns
    -------
    list[(str, str)]  (molblock, zinc_id) pairs, at most ``target_n``.
    """
    if min_per_charge * 3 > target_n:
        raise ValueError(
            f"min_per_charge * 3 ({min_per_charge * 3}) exceeds target_n ({target_n}). "
            "Lower --min-per-charge."
        )

    combined_capacity = target_n - min_per_charge * 3
    rng = random.Random(seed)

    charge_reservoirs: dict[int, list] = {-1: [], 0: [], 1: []}
    charge_counts:     dict[int, int]  = {-1: 0,  0: 0,  1: 0}
    combined_reservoir: list           = []
    combined_count      = 0
    total_seen          = 0
    total_failed        = 0
    total_repaired      = 0

    def feed_one(mb: str, zinc_id: str, charge: int) -> None:
        nonlocal combined_count, total_seen
        total_seen += 1
        if total_seen % 200_000 == 0:
            n_per_charge = {c: len(v) for c, v in charge_reservoirs.items()}
            n_combined   = len(combined_reservoir)
            print(
                f"  {total_seen:>10,} scanned | "
                f"per-charge: {n_per_charge[-1]}/{min_per_charge} anions, "
                f"{n_per_charge[1]}/{min_per_charge} cations, "
                f"{n_per_charge[0]}/{min_per_charge} neutral | "
                f"combined: {n_combined}/{combined_capacity} | "
                f"repaired: {total_repaired}",
                flush=True,
            )
        entry = (mb, zinc_id)
        charge_counts[charge] += 1
        _reservoir_insert(charge_reservoirs[charge], min_per_charge,
                          charge_counts[charge], entry, rng)
        combined_count += 1
        _reservoir_insert(combined_reservoir, combined_capacity,
                          combined_count, entry, rng)

    parse_workers = max(1, parse_workers)

    if parse_workers == 1:
        for sdf_path in sdf_files:
            try:
                for mol, repaired in _iter_sdf(sdf_path, smiles_dir):
                    if mol is None:
                        total_failed += 1
                        continue
                    if repaired:
                        total_repaired += 1
                    charge = _clamp_charge(Chem.GetFormalCharge(mol))
                    zinc_id = mol.GetProp('_Name') if mol.HasProp('_Name') else ''
                    feed_one(Chem.MolToMolBlock(mol), zinc_id, charge)
            except Exception as exc:
                print(f"  [WARN] error in {sdf_path}: {exc}", file=sys.stderr)
    else:
        n_files = len(sdf_files)
        max_in_flight = max(parse_workers * 8, 32)
        in_flight: dict = {}
        next_submit = 0
        next_consume = 0
        ready: dict[int, tuple] = {}

        def submit_while_room(ex: ProcessPoolExecutor) -> None:
            nonlocal next_submit
            while next_submit < n_files and len(in_flight) < max_in_flight:
                fut = ex.submit(_parse_sdf_file_worker, sdf_files[next_submit], smiles_dir)
                in_flight[fut] = next_submit
                next_submit += 1

        with ProcessPoolExecutor(max_workers=parse_workers) as ex:
            while next_consume < n_files:
                submit_while_room(ex)
                if not in_flight:
                    break
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    idx = in_flight.pop(fut)
                    try:
                        ready[idx] = fut.result()
                    except Exception as exc:
                        ready[idx] = ([], 0, 0, str(exc))

                while next_consume in ready:
                    entries, n_failed, n_repaired, err = ready.pop(next_consume)
                    sdf_path = sdf_files[next_consume]
                    if err is not None:
                        print(f"  [WARN] error in {sdf_path}: {err}", file=sys.stderr)
                    else:
                        total_failed += n_failed
                        total_repaired += n_repaired
                        for mb, zid, charge in entries:
                            feed_one(mb, zid, charge)
                    next_consume += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\nScanned   : {total_seen:,} molecules")
    print(f"Failed    : {total_failed:,} (RDKit parse / sanitize error)")
    print(f"Repaired  : {total_repaired:,} "
          f"({'template repair from ZINC SMILES' if smiles_dir else 'valence/charge fix'})")
    print("\nPer-charge reservoir fill:")
    for c in (-1, 0, 1):
        label = {-1: 'anion  (-1)', 0: 'neutral (0)', 1: 'cation (+1)'}[c]
        print(
            f"  {label}: {len(charge_reservoirs[c]):>5} sampled "
            f"(seen {charge_counts[c]:>10,})"
        )
    print(f"Combined reservoir : {len(combined_reservoir):>5} sampled "
          f"(seen {combined_count:>10,})")

    # ── Merge: per-charge guarantees + deduplicated combined fill ─────────────
    # Use zinc_id for deduplication when available; fall back to molblock identity.
    guaranteed = []
    seen_ids: set = set()
    for entries in charge_reservoirs.values():
        for mb, zid in entries:
            key = zid if zid else mb
            if key not in seen_ids:
                guaranteed.append((mb, zid))
                seen_ids.add(key)

    fill = []
    for mb, zid in combined_reservoir:
        key = zid if zid else mb
        if key not in seen_ids:
            fill.append((mb, zid))
            seen_ids.add(key)

    all_samples = guaranteed + fill
    rng.shuffle(all_samples)
    return all_samples[:target_n]


# ── Property summary ──────────────────────────────────────────────────────────

def _print_property_summary(samples: list) -> None:
    """Print charge counts and MW/logP statistics for the sampled set."""
    charges = []
    mws     = []
    logps   = []
    for mb, _ in samples:
        mol = Chem.MolFromMolBlock(mb, removeHs=False, sanitize=True)
        if mol is None:
            continue
        charges.append(_clamp_charge(Chem.GetFormalCharge(mol)))
        try:
            mws.append(Descriptors.MolWt(mol))
            logps.append(Descriptors.MolLogP(mol))
        except Exception:
            pass

    print("\n--- Final test set property summary ---")
    for c, label in [(-1, 'anion  (-1)'), (0, 'neutral (0)'), (1, 'cation (+1)')]:
        n = charges.count(c)
        print(f"  {label}: {n:>5}  ({100 * n / len(charges):.1f}%)")
    if mws:
        mean_mw  = sum(mws) / len(mws)
        mean_lp  = sum(logps) / len(logps)
        std_mw   = (sum((x - mean_mw) ** 2 for x in mws) / len(mws)) ** 0.5
        std_lp   = (sum((x - mean_lp) ** 2 for x in logps) / len(logps)) ** 0.5
        print(f"  MW    : mean={mean_mw:.1f}  std={std_mw:.1f}  "
              f"min={min(mws):.1f}  max={max(mws):.1f}")
        print(f"  logP  : mean={mean_lp:.2f}  std={std_lp:.2f}  "
              f"min={min(logps):.2f}  max={max(logps):.2f}")


# ── Output writers ─────────────────────────────────────────────────────────────

def write_sdf(samples: list, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as fh:
        for mb, _ in samples:
            fh.write(mb)
            if not mb.endswith('\n'):
                fh.write('\n')
            fh.write('$$$$\n')
    print(f"Written {len(samples)} molecules → {output_path}")


def write_ids(samples: list, ids_path: Path) -> None:
    ids_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ids_path, 'w') as fh:
        for _, zinc_id in samples:
            if zinc_id:
                fh.write(zinc_id + '\n')
    n_ids = sum(1 for _, zid in samples if zid)
    print(f"Written {n_ids} ZINC IDs → {ids_path}")


def _default_parse_workers() -> int:
    """Best-effort CPU count for optional parallel parsing (Slurm affinity, etc.)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, NotImplementedError, OSError):
        return max(1, os.cpu_count() or 1)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Charge-stratified random test set from ZINC20 filtered SDFs.")
    parser.add_argument('--sdf-dir', required=True,
                        help="Directory containing the cluster-representative .sdf "
                             "(or .sdf.gz) files (output of 110_extract_sdfs.sh).")
    parser.add_argument('--output', required=True,
                        help="Path for the output SDF file.  A sibling .ids.txt file "
                             "containing ZINC IDs is also written automatically.")
    parser.add_argument('--n-samples', type=int, default=1000,
                        help="Target number of molecules (default: 1000).")
    parser.add_argument('--min-per-charge', type=int, default=150,
                        help="Minimum molecules guaranteed for each charge class "
                             "(-1, 0, +1).  Must satisfy min_per_charge * 3 <= n_samples. "
                             "(default: 150)")
    parser.add_argument('--max-files', type=int, default=None,
                        help="Scan at most N charge-stratified SDF files (default: all). "
                             "Use for fast local testing (e.g. --max-files 500).")
    parser.add_argument('--seed', type=int, default=42,
                        help="Random seed (default: 42).")
    parser.add_argument('--smiles-dir', default=None,
                        help="ZINC20 smis/ root (XX/YYYY/XXYYYY.smi).  When given, bond "
                             "orders / charges are copied from the ZINC SMILES with "
                             "template_repair (same as relax_charges.py --smiles-dir); "
                             "molecules the template repair rejects are not sampled.")
    parser.add_argument(
        '--parse-workers', type=int, default=None, metavar='N',
        help="Parse SDFs with N worker processes; reservoir sampling stays serial in "
             "file order (default: CPU affinity / cpu_count, same as --parse-workers 0). "
             "Use 1 to force single-process parsing.",
    )
    args = parser.parse_args()

    if args.parse_workers is None or args.parse_workers == 0:
        parse_workers = _default_parse_workers()
    else:
        parse_workers = max(1, args.parse_workers)

    sdf_dir = Path(args.sdf_dir)
    # Sorted so the seeded shuffle below does not depend on filesystem listing order.
    all_files = sorted(
        [str(p) for p in sdf_dir.rglob('*.sdf')]
        + [str(p) for p in sdf_dir.rglob('*.sdf.gz')]
    )
    print(f"Found {len(all_files):,} SDF files in {sdf_dir}")

    if not all_files:
        print("No SDF files found.", file=sys.stderr)
        sys.exit(1)

    if args.smiles_dir:
        # A missing tranche .smi would make every molecule of that file fail and
        # silently bias the sample, so check them all before scanning.
        missing = sorted({
            Path(f).name[:6] for f in all_files
            if not (Path(args.smiles_dir) / Path(f).name[:2] / Path(f).name[2:6]
                    / f"{Path(f).name[:6]}.smi").exists()
        })
        if missing:
            sys.exit(f"[ERROR] {len(missing)} tranche(s) have no .smi under "
                     f"{args.smiles_dir}, e.g. {missing[:5]}")

    sdf_files, file_counts = _stratified_file_list(
        all_files, max_files=args.max_files, seed=args.seed
    )

    print("Files by charge class (before any max-files truncation):")
    print(f"  Anion   (M, -1): {file_counts[-1]:>6,}")
    print(f"  Neutral (N,  0): {file_counts[0]:>6,}")
    print(f"  Cation  (O, +1): {file_counts[1]:>6,}")
    if file_counts[None]:
        print(f"  Unclassified   : {file_counts[None]:>6,}")

    if args.max_files and args.max_files < len(all_files):
        print(
            f"Using charge-stratified subset of {len(sdf_files)} files "
            f"(--max-files {args.max_files}, ~{math.ceil(args.max_files / 3)} per class)"
        )
    else:
        print(f"Scanning all {len(sdf_files)} files (charge-stratified interleave)")

    print(
        f"\nTarget: {args.n_samples} molecules | "
        f"guaranteed {args.min_per_charge}/charge × 3 = {args.min_per_charge * 3} | "
        f"combined fill: {args.n_samples - args.min_per_charge * 3}"
    )
    print(f"Parse workers : {parse_workers}\n")

    sampled = reservoir_sample(
        sdf_files,
        target_n=args.n_samples,
        min_per_charge=args.min_per_charge,
        seed=args.seed,
        parse_workers=parse_workers,
        smiles_dir=args.smiles_dir,
    )

    print(f"\nSampled {len(sampled)} molecules (target {args.n_samples})")
    if len(sampled) < args.n_samples:
        print(
            f"[WARN] Only {len(sampled)} molecules obtained — "
            "try scanning more files (remove --max-files or increase it).",
            file=sys.stderr,
        )

    _print_property_summary(sampled)

    output_path = Path(args.output)
    write_sdf(sampled, output_path)

    # Derive IDs path: replace final .sdf suffix with .ids.txt
    ids_stem = output_path.stem
    if ids_stem.endswith('.sdf'):
        ids_stem = ids_stem[:-4]
    ids_path = output_path.with_name(ids_stem + '.ids.txt')
    write_ids(sampled, ids_path)


if __name__ == '__main__':
    main()
