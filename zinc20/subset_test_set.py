"""
subset_test_set.py — Diverse, MW-uniform, charge-balanced subset of an existing test set.

Takes the SDF written by sample_test_set.py (120_sample_test_set.sh) and selects a smaller subset
with a fixed number of molecules per charge class (default 100 anions, 100
neutrals, 100 cations).  Charge classes use the exact formal charge of each
record; molecules with |charge| > 1 are excluded.  Within each class the subset is

  1. **uniform in molecular weight** over [--mw-min, --mw-max) in --mw-bin wide
     bins (molecules outside the range are not eligible), and
  2. **diverse** in both chemotype and pharmacophore space.

Distance
--------
For every pair of molecules within a charge class:

    D = w * (1 - Tc_ECFP4) + (1 - w) * (1 - Tc_pharm)

  - ECFP4:  Morgan radius 2, 2048 bits, heavy-atom graph.
  - pharm:  topological pharmacophore fingerprint built from shepherd-score
            pharmacophores (``shepherd_score.pharm_utils.pharmacophore``):
            Acceptor, Donor, Aromatic, Hydrophobe, Halogen, Cation, Anion,
            ZnBinder.  Each pharmacophore is mapped to its atom set; the
            distance between two pharmacophores is the shortest bond path
            between their atom sets (0 = overlapping, e.g. a carboxylate that
            is Anion + ZnBinder + Acceptor).  Bits are set for
              * 1-point keys: (type, count) for count = 1..4 (count-aware),
              * 2-point keys: (type_i, type_j, distance bin),
              * 3-point keys: (types, distance bins of the triangle), canonical.
  - w:      --ecfp-weight (default 0.5).

Selection (per charge class)
----------------------------
  1. MW quotas: n_per_charge is split evenly across MW bins by water-filling —
     a bin with fewer molecules than its share contributes all of them and the
     remainder is redistributed to the other bins.
  2. Quota-constrained MaxMin: seeded with the medoid of the eligible
     molecules, each step adds the molecule farthest from everything already
     picked, considering only bins whose quota is not yet full.  Distances are
     global, so near-duplicates are avoided across bin boundaries too.

Diagnostics compare the subset with MW-stratified random subsets using the
same quotas, so the reported gain is purely from the diversity picking.

Outputs mirror sample_test_set.py: an SDF (original records, 3D + explicit H
preserved) and a sibling .ids.txt.

Usage:
    python ./zinc20/subset_test_set.py \\
        --input  test_set/test_1000.sdf \\
        --output test_set/test_300_mwuniform.sdf \\
        --n-per-charge 100 --mw-min 225 --mw-max 500 --mw-bin 25
"""

import argparse
import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from shepherd_score.pharm_utils.pharmacophore import get_pharmacophores
from shepherd_score.score.constants import P_TYPES

RDLogger.DisableLog('rdApp.*')

_CHARGE_LABELS = [(-1, 'anion  (-1)'), (0, 'neutral (0)'), (1, 'cation (+1)')]
_PHARM_TYPES = [t for t in P_TYPES if t != 'Dummy']


# ── Input ─────────────────────────────────────────────────────────────────────

def read_records(path: Path) -> list[dict]:
    """Split an SDF into raw records and parse each one.

    The raw text of each record is kept so the output is byte-identical to the
    input for the selected molecules.
    """
    text = path.read_text()
    records = []
    for block in text.split('$$$$\n'):
        if not block.strip():
            continue
        mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=True)
        if mol is None:
            print(f"WARNING: could not parse record {block.splitlines()[0]!r}",
                  file=sys.stderr)
            continue
        records.append({
            'block':   block,
            'zinc_id': block.splitlines()[0].strip(),
            'charge':  Chem.GetFormalCharge(mol),
            'mw':      Descriptors.MolWt(mol),
            'mol_h':   mol,
            'mol':     Chem.RemoveHs(mol),
        })
    return records


# ── Fingerprints / distances ──────────────────────────────────────────────────

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# Topological distance bins (bonds) for 2-/3-point pharmacophore keys.
_DIST_EDGES = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15])
_MAX_COUNT_BITS = 4
_FP_SIZE = 1 << 30


def shepherd_pharm_fp(mol_h: Chem.Mol) -> DataStructs.SparseBitVect:
    """Topological 1/2/3-point pharmacophore fingerprint from shepherd-score types.

    ``mol_h`` must carry explicit hydrogens and a conformer (needed by
    shepherd-score for donor / hydrophobe perception).
    """
    ph = get_pharmacophores(mol_h, multi_vector=False, return_atom_ids=True)
    types = ph.types.tolist()
    atom_sets = [sorted(a) for a in ph.atom_ids]
    n = len(types)

    dm = Chem.GetDistanceMatrix(mol_h)
    bins = np.zeros((n, n), dtype=int)
    for i, j in itertools.combinations(range(n), 2):
        d = dm[np.ix_(atom_sets[i], atom_sets[j])].min()
        bins[i, j] = bins[j, i] = int(np.searchsorted(_DIST_EDGES, d, side='right'))

    keys = set()
    for t, c in Counter(types).items():
        for k in range(1, min(c, _MAX_COUNT_BITS) + 1):
            keys.add((1, t, k))
    for i, j in itertools.combinations(range(n), 2):
        keys.add((2, *sorted((types[i], types[j])), bins[i, j]))
    for tri in itertools.combinations(range(n), 3):
        # Canonical form: lexicographically smallest over the 6 vertex orderings
        keys.add((3, *min(
            (types[a], types[b], types[c], bins[a, b], bins[a, c], bins[b, c])
            for a, b, c in itertools.permutations(tri))))

    fp = DataStructs.SparseBitVect(_FP_SIZE)
    for key in keys:
        # Tuples of ints hash deterministically (no PYTHONHASHSEED dependence).
        fp.SetBit(hash(key) % _FP_SIZE)
    return fp


def tanimoto_matrix(fps: list) -> np.ndarray:
    n = len(fps)
    sim = np.ones((n, n))
    for i in range(n - 1):
        sim[i, i + 1:] = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
        sim[i + 1:, i] = sim[i, i + 1:]
    return sim


# ── Selection ─────────────────────────────────────────────────────────────────

def mw_quotas(bin_sizes: np.ndarray, k: int) -> np.ndarray:
    """Split k across bins as evenly as possible, capped by each bin's size."""
    if bin_sizes.sum() < k:
        raise ValueError(f"only {bin_sizes.sum()} eligible molecules, need {k}")
    quotas = np.zeros_like(bin_sizes)
    while quotas.sum() < k:
        open_bins = np.flatnonzero(quotas < bin_sizes)
        share, extra = divmod(k - quotas.sum(), len(open_bins))
        # Hand leftovers to the open bins with the most spare molecules
        order = open_bins[np.argsort(-(bin_sizes[open_bins] - quotas[open_bins]),
                                     kind='stable')]
        for rank, b in enumerate(order):
            quotas[b] = min(bin_sizes[b], quotas[b] + share + (rank < extra))
    return quotas


def maxmin_select_quota(dist: np.ndarray, bin_of: np.ndarray,
                        quotas: np.ndarray) -> list[int]:
    """Greedy farthest-point selection subject to per-bin quotas.

    ``bin_of[i]`` is molecule i's MW bin, or -1 if it is ineligible.
    Seeded with the medoid of the eligible molecules (deterministic).
    """
    eligible = np.flatnonzero(bin_of >= 0)
    remaining = quotas.copy()
    sub = dist[np.ix_(eligible, eligible)]
    first = int(eligible[np.argmin(sub.sum(axis=1))])
    picked = [first]
    remaining[bin_of[first]] -= 1
    min_d = dist[first].copy()
    while len(picked) < quotas.sum():
        allowed = (bin_of >= 0) & (remaining[np.maximum(bin_of, 0)] > 0)
        allowed[picked] = False
        nxt = int(np.argmax(np.where(allowed, min_d, -1.0)))
        picked.append(nxt)
        remaining[bin_of[nxt]] -= 1
        min_d = np.minimum(min_d, dist[nxt])
    return picked


def stratified_random(bin_of: np.ndarray, quotas: np.ndarray,
                      rng: np.random.Generator) -> list[int]:
    idx = []
    for b, q in enumerate(quotas):
        idx.extend(rng.choice(np.flatnonzero(bin_of == b), q, replace=False))
    return idx


# ── Diagnostics ───────────────────────────────────────────────────────────────

def _bit_coverage(fps: list, idx, pool_idx) -> float:
    """Fraction of the eligible pool's on-bits present in the union of the subset."""
    pool_bits = set().union(*(fps[i].GetOnBits() for i in pool_idx))
    sub_bits = set().union(*(fps[i].GetOnBits() for i in idx))
    return len(sub_bits) / max(1, len(pool_bits))


def subset_metrics(idx, pool_idx, sim_e: np.ndarray, sim_p: np.ndarray,
                   dist: np.ndarray, ecfp: list, pharm: list,
                   scaffolds: list[str]) -> dict:
    idx = np.asarray(idx)
    iu = np.triu_indices(len(idx), 1)
    se = sim_e[np.ix_(idx, idx)]
    sp = sim_p[np.ix_(idx, idx)]
    nn = se.copy()
    np.fill_diagonal(nn, -1)
    cover = dist[np.ix_(pool_idx, idx)].min(axis=1)
    return {
        'ecfp_mean_sim':  se[iu].mean(),
        'pharm_mean_sim': sp[iu].mean(),
        'ecfp_mean_nn':   nn.max(axis=1).mean(),
        'ecfp_max_nn':    nn.max(),
        'cover_mean':     cover.mean(),
        'cover_max':      cover.max(),
        'ecfp_bits':      _bit_coverage(ecfp, idx, pool_idx),
        'pharm_bits':     _bit_coverage(pharm, idx, pool_idx),
        'scaffolds':      len({scaffolds[i] for i in idx}),
    }


_METRIC_FMT = [
    ('ecfp_mean_sim',  'ECFP4 mean pairwise Tc   (↓)', '{:.3f}'),
    ('pharm_mean_sim', 'Pharm mean pairwise Tc   (↓)', '{:.3f}'),
    ('ecfp_mean_nn',   'ECFP4 mean NN Tc         (↓)', '{:.3f}'),
    ('ecfp_max_nn',    'ECFP4 max NN Tc          (↓)', '{:.3f}'),
    ('cover_mean',     'Pool→subset mean dist    (↓)', '{:.3f}'),
    ('cover_max',      'Pool→subset max dist     (↓)', '{:.3f}'),
    ('ecfp_bits',      'ECFP4 bit coverage       (↑)', '{:.1%}'),
    ('pharm_bits',     'Pharm bit coverage       (↑)', '{:.1%}'),
    ('scaffolds',      'Unique Murcko scaffolds  (↑)', '{:.0f}'),
]


def _type_counts(pharm_types: list[set], idx) -> dict:
    return {t: sum(t in pharm_types[i] for i in idx) for t in _PHARM_TYPES}


# ── Output writers ────────────────────────────────────────────────────────────

def write_outputs(records: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as fh:
        for r in records:
            fh.write(r['block'])
            if not r['block'].endswith('\n'):
                fh.write('\n')
            fh.write('$$$$\n')
    print(f"Written {len(records)} molecules → {output_path}")
    ids_path = output_path.with_suffix('.ids.txt')
    with open(ids_path, 'w') as fh:
        for r in records:
            fh.write(r['zinc_id'] + '\n')
    print(f"Written {len(records)} ZINC IDs → {ids_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diverse, MW-uniform, charge-balanced subset of a test-set SDF.")
    parser.add_argument('--input', required=True,
                        help="Test-set SDF from sample_test_set.py (120_sample_test_set.sh).")
    parser.add_argument('--output', required=True,
                        help="Output SDF path.  A sibling .ids.txt is also written.")
    parser.add_argument('--n-per-charge', type=int, default=100,
                        help="Molecules per charge class (default: 100).")
    parser.add_argument('--mw-min', type=float, default=225.0,
                        help="Lower MW bound, inclusive (default: 225).")
    parser.add_argument('--mw-max', type=float, default=500.0,
                        help="Upper MW bound, exclusive (default: 500).")
    parser.add_argument('--mw-bin', type=float, default=25.0,
                        help="MW bin width for the uniform quota (default: 25).")
    parser.add_argument('--ecfp-weight', type=float, default=0.5,
                        help="Weight of ECFP4 distance vs pharmacophore distance "
                             "(default: 0.5).")
    parser.add_argument('--n-random', type=int, default=50,
                        help="MW-stratified random subsets used as a diagnostic "
                             "baseline (default: 50).")
    parser.add_argument('--seed', type=int, default=42,
                        help="Random seed for the random baseline (default: 42).")
    args = parser.parse_args()

    records = read_records(Path(args.input))
    print(f"Read {len(records)} molecules from {args.input}")
    # Exact formal charge only (no clamping): |charge| > 1 is never eligible.
    bad = [r for r in records if r['charge'] not in (-1, 0, 1)]
    for r in bad:
        print(f"  Excluding {r['zinc_id']}: formal charge {r['charge']:+d}")
    edges = np.arange(args.mw_min, args.mw_max + 1e-9, args.mw_bin)
    n_bins = len(edges) - 1
    print(f"n/charge: {args.n_per_charge} | ECFP weight: {args.ecfp_weight} | "
          f"MW bins: {n_bins} × {args.mw_bin:g} Da over [{args.mw_min:g}, {args.mw_max:g})")

    rng = np.random.default_rng(args.seed)
    selected = []
    for charge, label in _CHARGE_LABELS:
        pool = [r for r in records if r['charge'] == charge]
        k = args.n_per_charge

        mw = np.array([r['mw'] for r in pool])
        bin_of = np.digitize(mw, edges) - 1
        bin_of[(mw < args.mw_min) | (mw >= args.mw_max)] = -1
        bin_sizes = np.bincount(bin_of[bin_of >= 0], minlength=n_bins)
        try:
            quotas = mw_quotas(bin_sizes, k)
        except ValueError as e:
            sys.exit(f"ERROR ({label}): {e}")
        pool_idx = np.flatnonzero(bin_of >= 0)

        ecfp  = [_MORGAN.GetFingerprint(r['mol']) for r in pool]
        pharm = [shepherd_pharm_fp(r['mol_h']) for r in pool]
        pharm_types = [{P_TYPES[t] for t in get_pharmacophores(
                            r['mol_h'], multi_vector=False).types} for r in pool]
        sim_e, sim_p = tanimoto_matrix(ecfp), tanimoto_matrix(pharm)
        dist = args.ecfp_weight * (1 - sim_e) + (1 - args.ecfp_weight) * (1 - sim_p)
        scaffolds = [MurckoScaffold.MurckoScaffoldSmiles(mol=r['mol']) for r in pool]

        idx = maxmin_select_quota(dist, bin_of, quotas)

        m_sel = subset_metrics(idx, pool_idx, sim_e, sim_p, dist, ecfp, pharm, scaffolds)
        rand = [subset_metrics(stratified_random(bin_of, quotas, rng), pool_idx,
                               sim_e, sim_p, dist, ecfp, pharm, scaffolds)
                for _ in range(args.n_random)]
        m_all = subset_metrics(pool_idx, pool_idx, sim_e, sim_p, dist,
                               ecfp, pharm, scaffolds)

        print(f"\n=== {label}: {k} / {len(pool_idx)} eligible "
              f"({len(pool) - len(pool_idx)} outside MW range) ===")
        print(f"  {'MW bin':>11s}  " + ' '.join(f"{e:>4.0f}" for e in edges[:-1]))
        print(f"  {'pool':>11s}  " + ' '.join(f"{n:>4d}" for n in bin_sizes))
        print(f"  {'selected':>11s}  " + ' '.join(f"{q:>4d}" for q in quotas))
        print(f"\n  {'':30s} {'selected':>9s} {'strat-rnd':>9s} {'pool':>9s}")
        for key, name, fmt in _METRIC_FMT:
            r_mean = float(np.mean([r[key] for r in rand]))
            print(f"  {name:30s} {fmt.format(m_sel[key]):>9s} "
                  f"{fmt.format(r_mean):>9s} {fmt.format(m_all[key]):>9s}")
        tc_sel, tc_pool = _type_counts(pharm_types, idx), _type_counts(pharm_types, pool_idx)
        print("  Molecules containing each pharmacophore type (selected / eligible pool):")
        print("    " + '  '.join(f"{t} {tc_sel[t]}/{tc_pool[t]}"
                                 for t in _PHARM_TYPES if tc_pool[t]))

        selected.extend(pool[i] for i in idx)

    print()
    write_outputs(selected, Path(args.output))


if __name__ == '__main__':
    main()
