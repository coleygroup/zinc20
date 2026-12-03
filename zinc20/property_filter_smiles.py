"""
property_filter_smiles.py — Analyze and filter SMILES-based properties of representative molecules.

Streams .smi files in parallel, computing RDKit properties for each molecule whose
ZINC ID is in the keep-IDs set. Supports two modes:

  --analyze-only  Compute full property statistics across all representatives and
                  print a summary report. No --output keep-IDs file. Use this first
                  to decide on filter thresholds (optional --logp-smiles-out / --qed-smiles-out).

  Filter mode (default)  Apply filter criteria and write passing ZINC IDs to --output.
                  A statistics report is also printed.

Parallelism: .smi files are distributed across --num-workers processes. The keep-IDs
frozenset is loaded once in the parent and inherited by workers via fork copy-on-write
(no redundant file-reads or pickling of the ID set).

Usage — analyze only:
    python ./zinc20/property_filter_smiles.py \\
        --keep-ids    representatives.txt \\
        --smi-list    smi_list.txt \\
        --analyze-only \\
        --num-workers 60 --verbose

    Optional: write unsanitized SMILES for high logP or low QED (works with --analyze-only).
        TSV columns: zinc_id, logP or QED, tranche_2, tranche_4 (from .smi basename), SMILES.
        ... --logp-smiles-out high_logp.tsv 12
        ... --qed-smiles-out low_qed.tsv 0.35

  --substructure-only  Check adamantane (C1C2CC3CC1CC(C2)C3) prevalence only.
                  All other property calculations (MW, logP, QED, rings, PAINS, Dundee,
                  elements) are skipped. Requires --analyze-only.
    python ./zinc20/property_filter_smiles.py \\
        --keep-ids    representatives.txt \\
        --smi-list    smi_list.txt \\
        --analyze-only --substructure-only \\
        --num-workers 60 --verbose

Usage — filter mode:
    python ./zinc20/property_filter_smiles.py \\
        --keep-ids            representatives.txt \\
        --smi-list            smi_list.txt \\
        --output              property_keep_ids.txt \\
        --allowed-charges     -1,0,1 \\
        --max-ring-size       7 \\
        --max-rotatable-bonds 7 \\
        --exclude-elements    Si,P,I \\
        --num-workers 60 --verbose
"""

import argparse
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool

from rdkit import Chem
from rdkit.Chem import QED, rdMolDescriptors, Crippen, Descriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

# Structural-alert catalogs — built once at import time, inherited by workers via fork COW.
_params = FilterCatalogParams()
_params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS_CATALOG = FilterCatalog(_params)

_params = FilterCatalogParams()
_params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
_BRENK_CATALOG = FilterCatalog(_params)
del _params

# Adamantane scaffold (C1C2CC3CC1CC(C2)C3) — compiled once, inherited by workers via fork COW.
_ADAMANTANE_PATTERN = Chem.MolFromSmiles('C1C2CC3CC1CC(C2)C3')

# Module-level keep-IDs set. Populated in the parent process before forking workers
# so that all workers inherit a copy-on-write reference — no pickling overhead.
# Set to None when no --keep-ids is provided; workers then process every molecule.
_KEEP_IDS: frozenset | None = frozenset()


def neutralize_atoms(mol):
    pattern = Chem.MolFromSmarts("[+1!h0!$([*]~[-1,-2,-3,-4]),-1!$([*]~[+1,+2,+3,+4])]")
    at_matches = mol.GetSubstructMatches(pattern)
    at_matches_list = [y[0] for y in at_matches]
    if len(at_matches_list) > 0:
        for at_idx in at_matches_list:
            atom = mol.GetAtomWithIdx(at_idx)
            chg = atom.GetFormalCharge()
            hcount = atom.GetTotalNumHs()
            atom.SetFormalCharge(0)
            atom.SetNumExplicitHs(hcount - chg)
            atom.UpdatePropertyCache()
    return mol


def _logp_mol(mol: 'Chem.Mol') -> float:
    """
    Compute logP on a sanitized, uncharged copy of mol.

    Standardising before calling MolLogP avoids inflated values that arise from
    unusual protonation states in the raw ZINC20 SDF/SMILES files.
    Falls back to computing logP on the original mol if standardisation fails.
    """
    try:
        mol_std = Chem.RWMol(Chem.RemoveHs(mol))
        Chem.SanitizeMol(mol_std)
        mol_std = neutralize_atoms(mol_std)
        return Crippen.MolLogP(mol_std)
    except Exception:
        return Crippen.MolLogP(mol)


def _qed_mol(mol: 'Chem.Mol') -> float:
    """
    Compute RDKit QED on a sanitized, uncharged copy of mol (same pipeline as logP).

    Falls back to QED on the original mol if standardisation fails.
    """
    try:
        mol_std = Chem.RWMol(Chem.RemoveHs(mol))
        Chem.SanitizeMol(mol_std)
        mol_std = neutralize_atoms(mol_std)
        return QED.qed(mol_std)
    except Exception:
        return QED.qed(mol)


# ── Utilities ─────────────────────────────────────────────────────────────────

# ZINC20 .smi files are named like BEEDRO.smi — first 6 letters are the tranche (XXYYYY).
_TRANCHE_SMI_BASENAME_RE = re.compile(r'^([A-Za-z]{6})')


def tranche_parts_from_smi_path(smi_path: str) -> tuple[str, str]:
    """Return (2-letter, 4-letter) tranche parts from the .smi file basename, or ('?', '????')."""
    base = os.path.basename(smi_path)
    m = _TRANCHE_SMI_BASENAME_RE.match(base)
    if not m:
        return ("?", "????")
    code = m.group(1).upper()
    return code[:2], code[2:]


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


def high_logp_smiles_only(
    records: list[tuple[str, str, float, str, str]],
) -> list[str]:
    """Extract unsanitized SMILES from records returned by run(..., logp_smiles_threshold=...)."""
    return [smiles for _zinc_id, smiles, _logp, _t2, _t4 in records]


def low_qed_smiles_only(
    records: list[tuple[str, str, float, str, str]],
) -> list[str]:
    """Extract unsanitized SMILES from records returned by run(..., qed_smiles_threshold=...)."""
    return [smiles for _zinc_id, smiles, _qed, _t2, _t4 in records]


def _empty_stats() -> dict:
    return {
        "total": 0,
        "parse_errors": 0,
        "has_si": 0,
        "has_p": 0,
        "has_i": 0,
        "has_cyclopropane": 0,
        "has_adamantane": 0,
        "has_pains": 0,
        "has_dundee": 0,
        "has_pains_and_dundee": 0,
        "charge_dist": Counter(),           # {formal_charge: n_molecules}
        "max_ring_dist": Counter(),         # {max_ring_size: n_molecules}; 0 = acyclic
        "rotatable_dist": Counter(),        # {n_rotatable_bonds: n_molecules}
        "element_counts": Counter(),        # {element_symbol: n_molecules_containing_it}
        "mw_bins": Counter(),               # {round(MW / 10) * 10: n_molecules} 10-Da bins
        "mw_sum": 0.0,
        "mw_sum_sq": 0.0,
        "mw_min": float("inf"),
        "mw_max": float("-inf"),
        "logp_bins": Counter(),             # {round(logP): n_molecules} integer-binned histogram
        "logp_sum": 0.0,                    # running sum for mean
        "logp_sum_sq": 0.0,                 # running sum-of-squares for std
        "logp_min": float("inf"),
        "logp_max": float("-inf"),
        "qed_bins": Counter(),              # {round(QED, 2): n_molecules}
        "qed_sum": 0.0,
        "qed_sum_sq": 0.0,
        "qed_min": float("inf"),
        "qed_max": float("-inf"),
        "cyclopropane_count_dist": Counter(), # {n_cyclopropane_rings: n_molecules}
    }


def _merge_stats(total: dict, worker: dict) -> None:
    total["total"]          += worker["total"]
    total["parse_errors"]   += worker["parse_errors"]
    total["has_si"]         += worker["has_si"]
    total["has_p"]          += worker["has_p"]
    total["has_i"]          += worker["has_i"]
    total["has_cyclopropane"]     += worker["has_cyclopropane"]
    total["has_adamantane"]       += worker["has_adamantane"]
    total["has_pains"]            += worker["has_pains"]
    total["has_dundee"]           += worker["has_dundee"]
    total["has_pains_and_dundee"] += worker["has_pains_and_dundee"]
    total["charge_dist"]    += worker["charge_dist"]
    total["max_ring_dist"]  += worker["max_ring_dist"]
    total["rotatable_dist"] += worker["rotatable_dist"]
    total["element_counts"] += worker["element_counts"]
    total["mw_bins"]         += worker["mw_bins"]
    total["mw_sum"]          += worker["mw_sum"]
    total["mw_sum_sq"]       += worker["mw_sum_sq"]
    if worker["total"] > 0:
        total["mw_min"] = min(total["mw_min"], worker["mw_min"])
        total["mw_max"] = max(total["mw_max"], worker["mw_max"])
    total["logp_bins"]      += worker["logp_bins"]
    total["logp_sum"]       += worker["logp_sum"]
    total["logp_sum_sq"]    += worker["logp_sum_sq"]
    if worker["total"] > 0:
        total["logp_min"] = min(total["logp_min"], worker["logp_min"])
        total["logp_max"] = max(total["logp_max"], worker["logp_max"])
    total["qed_bins"]       += worker["qed_bins"]
    total["qed_sum"]        += worker["qed_sum"]
    total["qed_sum_sq"]     += worker["qed_sum_sq"]
    if worker["total"] > 0:
        total["qed_min"] = min(total["qed_min"], worker["qed_min"])
        total["qed_max"] = max(total["qed_max"], worker["qed_max"])
    total["cyclopropane_count_dist"] += worker["cyclopropane_count_dist"]


# ── Worker ────────────────────────────────────────────────────────────────────

def _analyze_file(
    args: tuple,
) -> tuple[
    list[str],
    dict,
    dict,
    list[tuple[str, str, float, str, str]],
    list[tuple[str, str, float, str, str]],
]:
    """Worker: stream one .smi file, compute RDKit properties for representatives.

    Every line in the file is checked against _KEEP_IDS (O(1) set lookup).
    Only matching lines trigger RDKit parsing and property computation.

    args: (smi_path, filter_config)
    Returns: (passing_zinc_ids, pre_filter_stats, post_filter_stats, high_logp_records,
              low_qed_records)
        passing_zinc_ids and post_filter_stats are always empty when
        filter_config["analyze_only"] is True.
        high_logp_records: (zinc_id, raw_smi, logp, tranche_2, tranche_4) when
        logp > logp_smiles_threshold; tranche parts from .smi basename (see tranche_parts_from_smi_path).
        low_qed_records: same shape with qed when qed < qed_smiles_threshold.
    """
    smi_path, filter_config = args
    tranche_2, tranche_4 = tranche_parts_from_smi_path(smi_path)

    analyze_only             = filter_config["analyze_only"]
    substructure_only        = filter_config.get("substructure_only", False)
    logp_smiles_threshold    = filter_config.get("logp_smiles_threshold")
    qed_smiles_threshold     = filter_config.get("qed_smiles_threshold")
    allowed_charges          = filter_config["allowed_charges"]          # set[int] | None
    max_ring_size            = filter_config["max_ring_size"]            # int | None
    max_rotatable            = filter_config["max_rotatable_bonds"]      # int | None
    exclude_elements         = filter_config["exclude_elements"]         # frozenset[str]
    exclude_pains            = filter_config["exclude_pains"]            # bool
    exclude_dundee           = filter_config["exclude_dundee"]           # bool
    max_mw                   = filter_config["max_mw"]                   # float | None
    max_logp_filter          = filter_config["max_logp"]                 # float | None
    min_logp_filter          = filter_config["min_logp"]                 # float | None
    min_qed_filter           = filter_config["min_qed"]                  # float | None

    stats = _empty_stats()
    passing_stats = _empty_stats()
    passing_ids: list[str] = []
    high_logp_records: list[tuple[str, str, float, str, str]] = []
    low_qed_records: list[tuple[str, str, float, str, str]] = []

    with open(smi_path, 'r', buffering=1 << 20) as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            raw_smi = parts[0]

            zinc_id = normalize_zinc_id(parts[1])
            if _KEEP_IDS is not None and zinc_id not in _KEEP_IDS:
                continue

            # ── RDKit parsing ────────────────────────────────────────────────
            mol = Chem.MolFromSmiles(raw_smi)
            if mol is None:
                stats["parse_errors"] += 1
                continue

            stats["total"] += 1

            # Adamantane substructure (C1C2CC3CC1CC(C2)C3) — always computed.
            has_adamantane = mol.HasSubstructMatch(_ADAMANTANE_PATTERN)
            if has_adamantane:
                stats["has_adamantane"] += 1

            # All remaining property computations are skipped in --substructure-only mode.
            if not substructure_only:
                # Molecular weight (average, consistent with ZINC tranche encoding)
                mw = Descriptors.MolWt(mol)
                mw_bin = round(mw / 10) * 10
                stats["mw_bins"][mw_bin] += 1
                stats["mw_sum"]    += mw
                stats["mw_sum_sq"] += mw * mw
                if mw < stats["mw_min"]:
                    stats["mw_min"] = mw
                if mw > stats["mw_max"]:
                    stats["mw_max"] = mw

                # Formal charge
                charge = Chem.GetFormalCharge(mol)
                stats["charge_dist"][charge] += 1

                # Elements present in this molecule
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

                # Ring topology
                ring_info = mol.GetRingInfo()
                rings = ring_info.AtomRings()
                max_ring = max((len(r) for r in rings), default=0)
                stats["max_ring_dist"][max_ring] += 1

                # Cyclopropane: 3-membered all-carbon rings (count all, not just first)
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

                # Rotatable bonds
                n_rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
                stats["rotatable_dist"][n_rot] += 1

                # LogP (Wildman-Crippen, computed on standardized mol)
                logp = _logp_mol(mol)
                if logp_smiles_threshold is not None and logp > logp_smiles_threshold:
                    high_logp_records.append(
                        (zinc_id, raw_smi, logp, tranche_2, tranche_4))
                stats["logp_bins"][round(logp)] += 1
                stats["logp_sum"]    += logp
                stats["logp_sum_sq"] += logp * logp
                if logp < stats["logp_min"]:
                    stats["logp_min"] = logp
                if logp > stats["logp_max"]:
                    stats["logp_max"] = logp

                # QED (same standardisation path as logP)
                qed = _qed_mol(mol)
                if qed_smiles_threshold is not None and qed < qed_smiles_threshold:
                    low_qed_records.append(
                        (zinc_id, raw_smi, qed, tranche_2, tranche_4))
                rq = round(qed, 2)
                stats["qed_bins"][rq] += 1
                stats["qed_sum"]    += qed
                stats["qed_sum_sq"] += qed * qed
                if qed < stats["qed_min"]:
                    stats["qed_min"] = qed
                if qed > stats["qed_max"]:
                    stats["qed_max"] = qed

                # Structural alerts (PAINS & Dundee/Brenk)
                has_pains  = _PAINS_CATALOG.HasMatch(mol)
                has_dundee = _BRENK_CATALOG.HasMatch(mol)
                if has_pains:
                    stats["has_pains"] += 1
                if has_dundee:
                    stats["has_dundee"] += 1
                if has_pains and has_dundee:
                    stats["has_pains_and_dundee"] += 1

            # ── Filter check (skipped in analyze-only mode) ──────────────────
            if not analyze_only:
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
                # Molecule passed all filters — record in passing_stats.
                passing_ids.append(zinc_id)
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

    return passing_ids, stats, passing_stats, high_logp_records, low_qed_records


# ── Main streaming logic ──────────────────────────────────────────────────────

def run(
    keep_ids: frozenset,
    smi_list_path: str,
    output_path: str | None,
    filter_config: dict,
    num_workers: int = 1,
    verbose: bool = False,
    logp_smiles_threshold: float | None = None,
    qed_smiles_threshold: float | None = None,
) -> tuple[
    int,
    dict,
    dict,
    list[tuple[str, str, float, str, str]],
    list[tuple[str, str, float, str, str]],
]:
    """Stream all .smi files, analyze and optionally filter representatives.

    keep_ids must be set as the module-level _KEEP_IDS before calling Pool()
    so that forked workers inherit it via copy-on-write.

    Returns (n_passing, pre_filter_stats, post_filter_stats, high_logp_records, low_qed_records).
    post_filter_stats is empty when filter_config["analyze_only"] is True.
    high_logp_records: logp > logp_smiles_threshold when set; each row includes tranche_2, tranche_4.
    low_qed_records: qed < qed_smiles_threshold when set; same tuple shape with qed.
    """
    from tqdm import tqdm

    with open(smi_list_path) as fh:
        smi_paths = [line.rstrip('\n') for line in fh if line.strip()]

    print(f"  {len(smi_paths):,} .smi files to process.", file=sys.stderr)

    fc = {
        **filter_config,
        "logp_smiles_threshold": logp_smiles_threshold,
        "qed_smiles_threshold": qed_smiles_threshold,
    }
    tasks = [(p, fc) for p in smi_paths]
    agg = _empty_stats()
    agg_passing = _empty_stats()
    n_passing = 0
    high_logp_all: list[tuple[str, str, float, str, str]] = []
    low_qed_all: list[tuple[str, str, float, str, str]] = []

    out_fh = open(output_path, 'w') if output_path else None
    try:
        if num_workers <= 1:
            results_iter = map(_analyze_file, tasks)
            if verbose:
                results_iter = tqdm(
                    results_iter, total=len(tasks), desc="smi files",
                    unit="file", miniters=50, maxinterval=10000, file=sys.stderr,
                )
            for passing_ids, worker_stats, worker_passing_stats, high_logp, low_qed in results_iter:
                _merge_stats(agg, worker_stats)
                _merge_stats(agg_passing, worker_passing_stats)
                if high_logp:
                    high_logp_all.extend(high_logp)
                if low_qed:
                    low_qed_all.extend(low_qed)
                if out_fh and passing_ids:
                    out_fh.write('\n'.join(passing_ids) + '\n')
                    n_passing += len(passing_ids)
        else:
            # _KEEP_IDS must be set in parent before Pool() so workers inherit via fork.
            with Pool(num_workers) as pool:
                results_iter = pool.imap(_analyze_file, tasks, chunksize=2)
                if verbose:
                    results_iter = tqdm(
                        results_iter, total=len(tasks), desc="smi files",
                        unit="file", miniters=50, maxinterval=10000, file=sys.stderr,
                    )
                for passing_ids, worker_stats, worker_passing_stats, high_logp, low_qed in results_iter:
                    _merge_stats(agg, worker_stats)
                    _merge_stats(agg_passing, worker_passing_stats)
                    if high_logp:
                        high_logp_all.extend(high_logp)
                    if low_qed:
                        low_qed_all.extend(low_qed)
                    if out_fh and passing_ids:
                        out_fh.write('\n'.join(passing_ids) + '\n')
                        n_passing += len(passing_ids)
    finally:
        if out_fh:
            out_fh.close()

    return n_passing, agg, agg_passing, high_logp_all, low_qed_all


# ── Report printing ───────────────────────────────────────────────────────────

def _pct(n: int, total: int) -> str:
    if total == 0:
        return "  N/A"
    return f"{100 * n / total:8.4f}%"


def print_report(
    stats: dict,
    label: str = "Property Analysis Report",
    substructure_only: bool = False,
) -> None:
    import math

    total  = stats["total"]
    errors = stats["parse_errors"]

    print(f"\n{'='*65}", file=sys.stderr)
    print(label, file=sys.stderr)
    print(f"{'='*65}", file=sys.stderr)
    print(f"  Molecules analyzed : {total:>15,}", file=sys.stderr)
    print(f"  Parse errors       : {errors:>15,}", file=sys.stderr)

    if substructure_only:
        print("\n--- Substructure prevalence ---", file=sys.stderr)
        count = stats["has_adamantane"]
        print(f"  {'Adamantane':<20} {count:>12,}  ({_pct(count, total).strip()})",
              file=sys.stderr)
        print(f"{'='*65}\n", file=sys.stderr)
        return

    # Element prevalence (sorted by frequency descending)
    print("\n--- Element prevalence (molecules containing element) ---",
          file=sys.stderr)
    print(f"  {'Element':>8}  {'Count':>12}  {'%':>10}", file=sys.stderr)
    print(f"  {'-'*8}  {'-'*12}  {'-'*10}", file=sys.stderr)
    for elem, count in sorted(stats["element_counts"].items(), key=lambda x: -x[1]):
        print(f"  {elem:>8}  {count:>12,}  {_pct(count, total)}", file=sys.stderr)

    # Formal charge distribution
    print("\n--- Formal charge distribution ---", file=sys.stderr)
    print(f"  {'Charge':>8}  {'Count':>12}  {'%':>10}", file=sys.stderr)
    print(f"  {'-'*8}  {'-'*12}  {'-'*10}", file=sys.stderr)
    for charge in sorted(stats["charge_dist"]):
        count = stats["charge_dist"][charge]
        print(f"  {charge:>+8}  {count:>12,}  {_pct(count, total)}", file=sys.stderr)

    # Max ring size distribution
    print("\n--- Max ring size distribution ---", file=sys.stderr)
    print(f"  {'Max ring':>8}  {'Count':>12}  {'%':>10}", file=sys.stderr)
    print(f"  {'-'*8}  {'-'*12}  {'-'*10}", file=sys.stderr)
    for size in sorted(stats["max_ring_dist"]):
        label = "acyclic" if size == 0 else str(size)
        count = stats["max_ring_dist"][size]
        print(f"  {label:>8}  {count:>12,}  {_pct(count, total)}", file=sys.stderr)

    # Rotatable bond distribution
    print("\n--- Rotatable bond distribution ---", file=sys.stderr)
    print(f"  {'N rot':>8}  {'Count':>12}  {'%':>10}", file=sys.stderr)
    print(f"  {'-'*8}  {'-'*12}  {'-'*10}", file=sys.stderr)
    for n_rot in sorted(stats["rotatable_dist"]):
        count = stats["rotatable_dist"][n_rot]
        print(f"  {n_rot:>8}  {count:>12,}  {_pct(count, total)}", file=sys.stderr)

    # MW distribution
    print("\n--- MW distribution (RDKit average, 10 Da bins) ---", file=sys.stderr)
    if total > 0:
        mw_mean = stats["mw_sum"] / total
        mw_var  = stats["mw_sum_sq"] / total - mw_mean ** 2
        mw_std  = math.sqrt(max(mw_var, 0.0))
        mw_min  = stats["mw_min"] if stats["mw_min"] != float("inf")  else float("nan")
        mw_max  = stats["mw_max"] if stats["mw_max"] != float("-inf") else float("nan")
        print(f"  Mean={mw_mean:.1f}  Std={mw_std:.1f}  "
              f"Min={mw_min:.1f}  Max={mw_max:.1f}", file=sys.stderr)
        print(f"  {'MW bin':>10}  {'Count':>12}  {'%':>10}", file=sys.stderr)
        print(f"  {'-'*10}  {'-'*12}  {'-'*10}", file=sys.stderr)
        for bin_val in sorted(stats["mw_bins"]):
            count = stats["mw_bins"][bin_val]
            print(f"  {bin_val:>10.0f}  {count:>12,}  {_pct(count, total)}", file=sys.stderr)
    else:
        print("  (no data)", file=sys.stderr)

    # LogP distribution
    print("\n--- LogP distribution (Wildman-Crippen, integer bins) ---", file=sys.stderr)
    if total > 0:
        logp_mean = stats["logp_sum"] / total
        variance  = stats["logp_sum_sq"] / total - logp_mean ** 2
        logp_std  = math.sqrt(max(variance, 0.0))
        logp_min  = stats["logp_min"] if stats["logp_min"] != float("inf")  else float("nan")
        logp_max  = stats["logp_max"] if stats["logp_max"] != float("-inf") else float("nan")
        print(f"  Mean={logp_mean:.2f}  Std={logp_std:.2f}  "
              f"Min={logp_min:.2f}  Max={logp_max:.2f}", file=sys.stderr)
        print(f"  {'LogP bin':>10}  {'Count':>12}  {'%':>10}", file=sys.stderr)
        print(f"  {'-'*10}  {'-'*12}  {'-'*10}", file=sys.stderr)
        for bin_val in sorted(stats["logp_bins"]):
            count = stats["logp_bins"][bin_val]
            print(f"  {bin_val:>+10}  {count:>12,}  {_pct(count, total)}", file=sys.stderr)
    else:
        print("  (no data)", file=sys.stderr)

    # QED distribution (RDKit, 0.01 bins via round to 2 decimals)
    print("\n--- QED distribution (RDKit, bins = round(QED, 2)) ---", file=sys.stderr)
    if total > 0:
        qed_mean = stats["qed_sum"] / total
        variance_q = stats["qed_sum_sq"] / total - qed_mean ** 2
        qed_std = math.sqrt(max(variance_q, 0.0))
        qed_min = stats["qed_min"] if stats["qed_min"] != float("inf") else float("nan")
        qed_max = stats["qed_max"] if stats["qed_max"] != float("-inf") else float("nan")
        print(f"  Mean={qed_mean:.3f}  Std={qed_std:.3f}  "
              f"Min={qed_min:.3f}  Max={qed_max:.3f}", file=sys.stderr)
        print(f"  {'QED bin':>10}  {'Count':>12}  {'%':>10}", file=sys.stderr)
        print(f"  {'-'*10}  {'-'*12}  {'-'*10}", file=sys.stderr)
        for bin_val in sorted(stats["qed_bins"]):
            count = stats["qed_bins"][bin_val]
            print(f"  {bin_val:>10.2f}  {count:>12,}  {_pct(count, total)}", file=sys.stderr)
    else:
        print("  (no data)", file=sys.stderr)

    # Cyclopropane count per molecule
    print("\n--- Cyclopropane rings per molecule ---", file=sys.stderr)
    print(f"  {'N rings':>8}  {'Count':>12}  {'%':>10}", file=sys.stderr)
    print(f"  {'-'*8}  {'-'*12}  {'-'*10}", file=sys.stderr)
    for n_cp in sorted(stats["cyclopropane_count_dist"]):
        count = stats["cyclopropane_count_dist"][n_cp]
        print(f"  {n_cp:>8}  {count:>12,}  {_pct(count, total)}", file=sys.stderr)

    # Named substructure / element highlights
    print("\n--- Special prevalence ---", file=sys.stderr)
    highlights = [
        ("Silicon (Si)",    "has_si"),
        ("Phosphorus (P)",  "has_p"),
        ("Iodine (I)",      "has_i"),
        ("Cyclopropane",    "has_cyclopropane"),
        ("Adamantane",      "has_adamantane"),
        ("PAINS alerts",    "has_pains"),
        ("Dundee alerts",   "has_dundee"),
        ("PAINS + Dundee",  "has_pains_and_dundee"),
    ]
    for label, key in highlights:
        count = stats[key]
        print(f"  {label:<20} {count:>12,}  ({_pct(count, total).strip()})",
              file=sys.stderr)

    print(f"{'='*65}\n", file=sys.stderr)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze and/or filter SMILES-based properties of representative molecules.")
    parser.add_argument('--keep-ids', required=False, default=None,
                        help="Text file with one ZINC ID per line (e.g. representatives.txt). "
                             "If omitted, all molecules in the .smi files are processed.")
    parser.add_argument('--smi-list', required=True,
                        help="Ordered .smi path list (from make_smi_list.py).")
    parser.add_argument('--output', default=None,
                        help="Output keep-IDs file. Required unless --analyze-only.")
    parser.add_argument('--analyze-only', action='store_true',
                        help="Print statistics only; do not write --output keep-IDs file. "
                             "Does not affect --logp-smiles-out / --qed-smiles-out.")
    parser.add_argument('--substructure-only', action='store_true',
                        help="Only check adamantane (C1C2CC3CC1CC(C2)C3) substructure prevalence. "
                             "Skips all other property computations (MW, logP, QED, rings, PAINS, "
                             "Dundee, elements). Requires --analyze-only.")
    # Filter criteria
    parser.add_argument('--allowed-charges', default=None,
                        help="Comma-separated allowed formal charges, e.g. -1,0,1. "
                             "Molecules outside this set are removed.")
    parser.add_argument('--max-ring-size', type=int, default=None,
                        help="Remove molecules that contain any ring larger than N atoms.")
    parser.add_argument('--max-rotatable-bonds', type=int, default=None,
                        help="Remove molecules with more than N rotatable bonds.")
    parser.add_argument('--exclude-elements', default=None,
                        help="Comma-separated element symbols to exclude, e.g. Si,P,I. "
                             "Molecules containing any listed element are removed.")
    parser.add_argument('--exclude-pains', action='store_true',
                        help="Remove molecules that trigger any PAINS structural alert. "
                             "Only active in filter mode; PAINS prevalence is always tracked.")
    parser.add_argument('--exclude-dundee', action='store_true',
                        help="Remove molecules that trigger any Dundee (Brenk) structural alert. "
                             "Only active in filter mode; Dundee prevalence is always tracked.")
    parser.add_argument('--max-mw', type=float, default=None,
                        metavar='MW',
                        help="Remove molecules with MW (RDKit average) strictly greater than MW. "
                             "Only active in filter mode; MW distribution is always tracked.")
    parser.add_argument('--max-logp', type=float, default=None,
                        metavar='LOGP',
                        help="Remove molecules with logP (Wildman-Crippen) strictly greater than LOGP. "
                             "Only active in filter mode; logP distribution is always tracked.")
    parser.add_argument('--min-logp', type=float, default=None,
                        metavar='LOGP',
                        help="Remove molecules with logP (Wildman-Crippen) strictly less than LOGP. "
                             "Only active in filter mode; logP distribution is always tracked.")
    parser.add_argument('--min-qed', type=float, default=None,
                        metavar='QED',
                        help="Remove molecules with QED strictly less than QED. "
                             "Only active in filter mode; QED distribution is always tracked.")
    parser.add_argument('--num-workers', '-j', type=int, default=1,
                        help="Parallel worker processes (default: 1).")
    parser.add_argument('--verbose', '-v', action='store_true',
                        help="Show tqdm progress bars.")
    parser.add_argument(
        '--logp-smiles-out', nargs=2, default=None,
        metavar=('PATH', 'VALUE_THRESHOLD'),
        help="Write tab-separated: zinc_id, logP, tranche_2, tranche_4 (from .smi filename), "
             "unsanitized SMILES for representatives with logP strictly greater than "
             "VALUE_THRESHOLD (e.g. 12). Allowed with --analyze-only (not --output).",
    )
    parser.add_argument(
        '--qed-smiles-out', nargs=2, default=None,
        metavar=('PATH', 'VALUE_THRESHOLD'),
        help="Write tab-separated: zinc_id, QED, tranche_2, tranche_4 (from .smi filename), "
             "unsanitized SMILES for representatives with QED strictly less than "
             "VALUE_THRESHOLD (e.g. 0.35). Same standardisation as logP. "
             "Allowed with --analyze-only.",
    )
    args = parser.parse_args()

    if not args.analyze_only and args.output is None:
        parser.error("--output is required unless --analyze-only is set.")
    if args.substructure_only and not args.analyze_only:
        parser.error("--substructure-only requires --analyze-only.")

    # Parse filter criteria
    allowed_charges: set[int] | None = None
    if args.allowed_charges:
        allowed_charges = {int(c.strip()) for c in args.allowed_charges.split(',')}

    exclude_elements: frozenset[str] = frozenset()
    if args.exclude_elements:
        exclude_elements = frozenset(e.strip() for e in args.exclude_elements.split(','))

    filter_config = {
        "analyze_only":            args.analyze_only,
        "substructure_only":       args.substructure_only,
        "allowed_charges":         allowed_charges,
        "max_ring_size":           args.max_ring_size,
        "max_rotatable_bonds":     args.max_rotatable_bonds,
        "exclude_elements":        exclude_elements,
        "exclude_pains":           args.exclude_pains,
        "exclude_dundee":          args.exclude_dundee,
        "max_mw":                  args.max_mw,
        "max_logp":                args.max_logp,
        "min_logp":                args.min_logp,
        "min_qed":                 args.min_qed,
    }

    if args.keep_ids is not None:
        print("Loading keep-IDs...", file=sys.stderr)
        keep_ids = load_keep_ids(args.keep_ids)
        print(f"  {len(keep_ids):,} IDs loaded.", file=sys.stderr)
    else:
        keep_ids = None
        print("No --keep-ids provided; processing ALL molecules in .smi files.", file=sys.stderr)

    if args.substructure_only:
        print("Mode: substructure-only (adamantane prevalence; all other properties skipped).",
              file=sys.stderr)
    elif args.analyze_only:
        print("Mode: analyze-only (no --output keep-IDs file).", file=sys.stderr)
    else:
        print("Mode: filter.", file=sys.stderr)
        if allowed_charges is not None:
            print(f"  Allowed charges:       {sorted(allowed_charges)}", file=sys.stderr)
        if args.max_ring_size is not None:
            print(f"  Max ring size:         {args.max_ring_size}", file=sys.stderr)
        if args.max_rotatable_bonds is not None:
            print(f"  Max rotatable bonds:   {args.max_rotatable_bonds}", file=sys.stderr)
        if exclude_elements:
            print(f"  Excluded elements:     {sorted(exclude_elements)}", file=sys.stderr)
        if args.exclude_pains:
            print("  Exclude PAINS:         yes", file=sys.stderr)
        if args.exclude_dundee:
            print("  Exclude Dundee:        yes", file=sys.stderr)
        if args.max_mw is not None:
            print(f"  Max MW:                {args.max_mw}", file=sys.stderr)
        if args.max_logp is not None:
            print(f"  Max logP:              {args.max_logp}", file=sys.stderr)
        if args.min_logp is not None:
            print(f"  Min logP:              {args.min_logp}", file=sys.stderr)
        if args.min_qed is not None:
            print(f"  Min QED:               {args.min_qed}", file=sys.stderr)

    # Set module-level keep_ids BEFORE creating Pool so workers inherit via fork COW.
    global _KEEP_IDS
    _KEEP_IDS = keep_ids

    logp_smiles_out_path: str | None = None
    logp_smiles_threshold: float | None = None
    if args.logp_smiles_out is not None:
        logp_smiles_out_path, thr_s = args.logp_smiles_out
        try:
            logp_smiles_threshold = float(thr_s)
        except ValueError:
            parser.error(
                f"--logp-smiles-out VALUE_THRESHOLD must be a number, got {thr_s!r}")
        print(f"  logP SMILES list: {logp_smiles_out_path} (logP > {logp_smiles_threshold})",
              file=sys.stderr)

    qed_smiles_out_path: str | None = None
    qed_smiles_threshold: float | None = None
    if args.qed_smiles_out is not None:
        qed_smiles_out_path, qthr_s = args.qed_smiles_out
        try:
            qed_smiles_threshold = float(qthr_s)
        except ValueError:
            parser.error(
                f"--qed-smiles-out VALUE_THRESHOLD must be a number, got {qthr_s!r}")
        print(f"  QED SMILES list: {qed_smiles_out_path} (QED < {qed_smiles_threshold})",
              file=sys.stderr)

    n_passing, stats, passing_stats, high_logp_records, low_qed_records = run(
        keep_ids=keep_ids,
        smi_list_path=args.smi_list,
        output_path=None if args.analyze_only else args.output,
        filter_config=filter_config,
        num_workers=args.num_workers,
        verbose=args.verbose,
        logp_smiles_threshold=logp_smiles_threshold,
        qed_smiles_threshold=qed_smiles_threshold,
    )

    print_report(
        stats,
        label="Pre-filter Report (all representatives)",
        substructure_only=args.substructure_only,
    )

    if not args.analyze_only:
        total = stats["total"]
        print(f"  {n_passing:,} / {total:,} molecules passed all filters "
              f"({_pct(n_passing, total).strip()}).", file=sys.stderr)
        print_report(passing_stats, label="Post-filter Report (passing molecules only)")
        print(f"Output written to: {args.output}", file=sys.stderr)
        print("Next step: 050_intersect_sdf_ids.sh with this file as PROPERTY_KEEP_IDS",
              file=sys.stderr)

    if logp_smiles_out_path is not None and high_logp_records:
        high_logp_records.sort(key=lambda t: (-t[2], t[0]))
        with open(logp_smiles_out_path, 'w') as fh:
            for zinc_id, raw_smi, logp, tr2, tr4 in high_logp_records:
                fh.write(f"{zinc_id}\t{logp:.6f}\t{tr2}\t{tr4}\t{raw_smi}\n")
        print(f"Wrote {len(high_logp_records):,} rows with logP > {logp_smiles_threshold} "
              f"to {logp_smiles_out_path}",
              file=sys.stderr)
    elif logp_smiles_out_path is not None:
        with open(logp_smiles_out_path, 'w') as fh:
            pass
        print(f"No representatives with logP > {logp_smiles_threshold}; "
              f"wrote empty {logp_smiles_out_path}",
              file=sys.stderr)

    if qed_smiles_out_path is not None and low_qed_records:
        low_qed_records.sort(key=lambda t: (t[2], t[0]))
        with open(qed_smiles_out_path, 'w') as fh:
            for zinc_id, raw_smi, qed, tr2, tr4 in low_qed_records:
                fh.write(f"{zinc_id}\t{qed:.6f}\t{tr2}\t{tr4}\t{raw_smi}\n")
        print(f"Wrote {len(low_qed_records):,} rows with QED < {qed_smiles_threshold} "
              f"to {qed_smiles_out_path}",
              file=sys.stderr)
    elif qed_smiles_out_path is not None:
        with open(qed_smiles_out_path, 'w') as fh:
            pass
        print(f"No representatives with QED < {qed_smiles_threshold}; "
              f"wrote empty {qed_smiles_out_path}",
              file=sys.stderr)


if __name__ == '__main__':
    main()
