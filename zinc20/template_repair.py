"""
template_repair.py — Assign bond orders / formal charges to ZINC20 SDF conformers
from the ZINC reference SMILES, with validated fallback to valence-based repair.

Background
----------
ZINC20 SDF shards (OpenBabel) carry correct 3D coordinates and every explicit
hydrogen, but sometimes lose formal charges and, for some groups, bond orders:

  * sulfonates / sulfates written as S(-O)(-O)(-O)        (S=O lost)
  * phosphates / phosphonates written with P-O only       (P=O lost)
  * aromatic N-oxides with ring bonds written as single   (ring C=C / C=N lost)

``charge_repair.sanitize_with_repair`` infers charges from explicit valence,
which is correct when only the charge annotations are missing, but produces
-3 sulfonates, ``[PH]`` phosphates and radical-anion N-oxides when bond
orders are lost too.  The ZINC reference SMILES (ChemAxon, pH 7) still encodes
the correct Lewis structure, so whenever the SMILES and the SDF describe the
same atoms with the same connectivity, we copy bond orders and charges from
the SMILES onto the SDF graph and keep the SDF coordinates.

Decision procedure (``repair_from_template``)
---------------------------------------------
  1. Heavy-atom composition, hydrogen count and connectivity (ignoring bond
     orders and charges) all match the SMILES -> outcome ``template``:
     bond orders and charges are taken from the kekulized SMILES.
  2. Otherwise the SDF is a genuinely different protonation state (different
     H count -> ``sdf_protomer``; same H count but H on a different atom ->
     ``sdf_tautomer``) or has no SMILES (``sdf_no_smiles``).  The SDF is kept
     and charges are inferred with ``sanitize_with_repair``.
  3. Every result, from either branch, must pass validation or is rejected:
       - RDKit sanitization succeeds           (``reject_sanitize``)
       - no implicit hydrogens on any atom      (``reject_implicit_h``)
         (ZINC SDFs list all H explicitly; an implicit H means a lost
         multiple bond was "filled" with a phantom H)
       - no radicals, even electron count      (``reject_odd_electrons``)
       - net charge equals the tranche charge  (``reject_tranche_charge``)
         when ``tranche_charge`` is given
     and, for the SDF-fallback branch only:
       - no S/P with >= 2 terminal O- and no    (``reject_lost_bond_orders``)
         multiple bond, i.e. S(-O-)3 / P(-O-)n patterns whose wrong charge
         can be offset by cations and so escape the tranche-charge check

Usage::

    from rdkit import Chem
    from zinc20.template_repair import repair_from_template, tranche_charge

    raw = Chem.MolFromMolBlock(block, removeHs=False, sanitize=False)
    mol, outcome = repair_from_template(raw, smiles, tranche_charge('CDADRM'))
    if mol is None:
        ...  # outcome starts with 'reject_'
"""

from __future__ import annotations

import os
from collections import Counter

from rdkit import Chem

from zinc20.build_zinc_id_index import normalize_zinc_id
from zinc20.charge_repair import sanitize_with_repair

__all__ = ["repair_from_template", "tranche_charge", "validate", "load_tranche_smiles", "OUTCOMES"]

OUTCOMES = (
    "template", "sdf_protomer", "sdf_tautomer", "sdf_no_smiles",
    "reject_parse", "reject_sanitize", "reject_implicit_h",
    "reject_odd_electrons", "reject_tranche_charge", "reject_lost_bond_orders",
)

# ZINC20 tranche naming: <MW><logP><reactivity><purchasability><pH><charge>,
# e.g. CDADRM -> charge letter 'M'.
_TRANCHE_CHARGE = {"L": -2, "M": -1, "N": 0, "O": 1, "P": 2}


def tranche_charge(tranche: str) -> int | None:
    """Net charge encoded in the last letter of a 6-letter ZINC20 tranche name."""
    return _TRANCHE_CHARGE.get(tranche[-1]) if len(tranche) == 6 else None


def load_tranche_smiles(smi_dir: str, tranche: str, wanted: set | None = None) -> dict:
    """Map normalized ZINC ID -> reference SMILES from ``smi_dir/XX/YYYY/XXYYYY.smi``.

    Only IDs in ``wanted`` (normalized) are kept when given, which keeps memory
    small for the >1 GB tranche files.  Returns {} if the file does not exist.
    """
    path = os.path.join(smi_dir, tranche[:2], tranche[2:], f"{tranche}.smi")
    ref = {}
    if not os.path.exists(path):
        return ref
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            zid = normalize_zinc_id(parts[1])
            if wanted is None or zid in wanted:
                ref[zid] = parts[0]
    return ref


def _skeleton(mol: Chem.Mol) -> Chem.Mol:
    """Element-labelled connectivity graph: all bonds single, no charges/aromaticity."""
    sk = Chem.RWMol(mol)
    for atom in sk.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetIsAromatic(False)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        atom.SetNumRadicalElectrons(0)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in sk.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    sk.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(sk)
    return sk.GetMol()


def _composition(mol: Chem.Mol) -> Counter:
    return Counter(a.GetAtomicNum() for a in mol.GetAtoms())


def _apply_template(raw: Chem.Mol, ref_h: Chem.Mol, match: tuple[int, ...]) -> Chem.Mol:
    """Copy kekulized bond orders and formal charges of ``ref_h`` onto ``raw``.

    ``match[i]`` is the ``raw`` atom index of ``ref_h`` atom ``i``.  Coordinates
    are those of ``raw``; stereochemistry is re-perceived from 3D.
    """
    mol = Chem.RWMol(raw)
    for i, ref_atom in enumerate(ref_h.GetAtoms()):
        atom = mol.GetAtomWithIdx(match[i])
        atom.SetFormalCharge(ref_atom.GetFormalCharge())
        atom.SetIsAromatic(False)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        atom.SetNumRadicalElectrons(0)
    for ref_bond in ref_h.GetBonds():
        bond = mol.GetBondBetweenAtoms(match[ref_bond.GetBeginAtomIdx()],
                                       match[ref_bond.GetEndAtomIdx()])
        bond.SetBondType(ref_bond.GetBondType())
        bond.SetIsAromatic(False)
    return mol.GetMol()


def _lost_hypervalent_bonds(mol: Chem.Mol) -> bool:
    """True if any S or P has >= 2 terminal O- and no multiple bond (S=O / P=O lost)."""
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() not in (15, 16) or atom.GetDegree() < 3:
            continue
        if any(b.GetBondType() != Chem.BondType.SINGLE for b in atom.GetBonds()):
            continue
        n_ominus = sum(n.GetAtomicNum() == 8 and n.GetFormalCharge() == -1 and n.GetDegree() == 1
                       for n in atom.GetNeighbors())
        if n_ominus >= 2:
            return True
    return False


def validate(mol: Chem.Mol, expected_charge: int | None = None) -> str | None:
    """Return a ``reject_*`` reason for a sanitized explicit-H molecule, or None if valid."""
    if any(a.GetNumImplicitHs() for a in mol.GetAtoms()):
        return "reject_implicit_h"
    n_electrons = sum(a.GetAtomicNum() for a in mol.GetAtoms()) - Chem.GetFormalCharge(mol)
    if n_electrons % 2 or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return "reject_odd_electrons"
    if expected_charge is not None and Chem.GetFormalCharge(mol) != expected_charge:
        return "reject_tranche_charge"
    return None


def _match_template(raw: Chem.Mol, smiles: str) -> tuple[Chem.Mol | None, str]:
    """Try to map the reference SMILES onto the SDF graph.

    Returns (ref_h, '') with ``ref_h`` kekulized and explicit-H when the atom
    composition matches, else (None, reason) where reason is 'sdf_protomer'
    (different H count / composition) or 'sdf_no_smiles' (unparseable SMILES).
    """
    ref = Chem.MolFromSmiles(smiles)
    if ref is None:
        return None, "sdf_no_smiles"
    ref_h = Chem.AddHs(ref)
    Chem.Kekulize(ref_h, clearAromaticFlags=True)
    if _composition(ref_h) != _composition(raw) or ref_h.GetNumBonds() != raw.GetNumBonds():
        return None, "sdf_protomer"
    return ref_h, ""


def repair_from_template(
    raw: Chem.Mol | None,
    smiles: str | None,
    expected_charge: int | None = None,
) -> tuple[Chem.Mol | None, str]:
    """Assign bond orders and formal charges to a raw ZINC20 SDF molecule.

    Parameters
    ----------
    raw : rdkit.Chem.Mol or None
        Molecule parsed with ``removeHs=False, sanitize=False`` (all H explicit).
        Not modified.
    smiles : str or None
        ZINC reference SMILES for the same ZINC ID, or None if unavailable.
    expected_charge : int or None
        Net charge the result must have (e.g. from ``tranche_charge``); not
        checked when None.

    Returns
    -------
    (mol, outcome) : tuple[Chem.Mol | None, str]
        ``mol`` is a sanitized explicit-H molecule with the SDF conformer, or
        None when ``outcome`` starts with ``reject_``.  See ``OUTCOMES``.
    """
    if raw is None:
        return None, "reject_parse"

    outcome = "sdf_no_smiles"
    mol = None
    if smiles is not None:
        ref_h, outcome = _match_template(raw, smiles)
        if ref_h is not None:
            match = _skeleton(raw).GetSubstructMatch(_skeleton(ref_h))
            if match:
                mol = _apply_template(raw, ref_h, match)
                outcome = "template"
            else:
                outcome = "sdf_tautomer"

    if mol is None:
        mol = sanitize_with_repair(Chem.Mol(raw))[0]
        if mol is None:
            return None, "reject_sanitize"
    elif Chem.SanitizeMol(mol, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
        return None, "reject_sanitize"

    Chem.AssignStereochemistryFrom3D(mol)
    if outcome != "template" and _lost_hypervalent_bonds(mol):
        return None, "reject_lost_bond_orders"
    reason = validate(mol, expected_charge)
    if reason is not None:
        return None, reason
    return mol, outcome
