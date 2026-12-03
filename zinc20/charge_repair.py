"""
charge_repair.py — Recover missing formal charges on ZINC20 SDF molecules.

ZINC20 SDF shards are produced by OpenBabel3D and frequently omit charge
annotations (no ``M  CHG`` line and no non-zero charge field in the atom block)
for anionic atoms like carboxylate / phenoxide O, sulfonate O, amide-N anions,
etc.  RDKit's standard sanitization pathway silently "repairs" these by adding
an implicit hydrogen (an under-valent O becomes a neutral OH), which collapses
the entire anion fraction of the dataset to ``Chem.GetFormalCharge(mol) == 0``.

For cations the problem is less common, because the only way OpenBabel can write
a quaternary nitrogen without valence errors is to emit an ``M  CHG`` line, so
those molecules round-trip correctly through RDKit.  Neutral molecules are also
unaffected.

This module detects and repairs the missing charges by inspecting the explicit
valence (sum of bond orders) of each atom before any implicit-H assignment:

    heteroatom        explicit_v   inferred formal charge
    ----------------  -----------  ----------------------
    N                 2            -1   (amide / sulfonamide anion)
    N                 4            +1   (quaternary N, cation)
    O                 1            -1   (carboxylate / phenoxide / alkoxide)
    O                 3            +1   (oxonium)
    S                 1            -1   (thiolate)
    S                 5            +1   (sulfonium)
    F/Cl/Br/I/At      2            +1   (halonium)

Only atoms with ``fc == 0`` are touched, so explicitly-charged atoms
(``M  CHG`` entries) are preserved verbatim.

Typical usage::

    from rdkit import Chem
    from zinc20.charge_repair import sanitize_with_repair

    suppl = Chem.ForwardSDMolSupplier(path, removeHs=False, sanitize=False)
    for raw in suppl:
        if raw is None:
            continue
        mol, repaired = sanitize_with_repair(raw)
        if mol is None:
            continue          # unrecoverable parse / valence error
        assert Chem.GetFormalCharge(mol) in (-1, 0, +1)

The returned molecule is fully sanitized and has any inferred charges
propagated to ``Chem.GetFormalCharge`` and to the molblock that
``Chem.MolToMolBlock`` subsequently emits.
"""

from __future__ import annotations

from rdkit import Chem


__all__ = ["fix_valence_and_charges", "sanitize_with_repair"]


def fix_valence_and_charges(mol: Chem.Mol) -> bool:
    """Infer missing formal charges from explicit valence.

    Inspects each atom's explicit valence (bond-order sum) and assigns a
    formal charge to common anion / cation patterns where the input SDF
    provided none.  ``atom.SetNoImplicit(True)`` is set on every repaired
    atom so that a subsequent full sanitization does *not* paper over the
    missing charge by adding an implicit hydrogen.

    Safe to call on raw (unsanitized) molecules: ``GetExplicitValence``
    depends only on the atom/bond graph that exists immediately after parsing.

    Atoms that already carry a non-zero formal charge are left untouched, so
    molecules with correctly-annotated ``M  CHG`` records round-trip
    unchanged.

    Returns
    -------
    bool
        True if at least one atom had its formal charge modified.
    """
    repaired = False
    for atom in mol.GetAtoms():
        if atom.GetFormalCharge() != 0:
            continue
        z = atom.GetAtomicNum()
        v = atom.GetExplicitValence()
        new_fc = 0
        if z == 7 and v == 4:
            new_fc = +1      # quaternary N
        elif z == 7 and v == 2:
            new_fc = -1      # amide / sulfonamide N anion
        elif z == 8 and v == 1:
            new_fc = -1      # carboxylate / phenoxide / alkoxide
        elif z == 8 and v == 3:
            new_fc = +1      # oxonium
        elif z == 16 and v == 5:
            new_fc = +1      # sulfonium
        elif z == 16 and v == 1:
            new_fc = -1      # thiolate
        elif z in (9, 17, 35, 53, 85) and v == 2:
            new_fc = +1      # halonium

        if new_fc != 0:
            atom.SetFormalCharge(new_fc)
            atom.SetNoImplicit(True)
            repaired = True
    return repaired


def sanitize_with_repair(mol: Chem.Mol) -> tuple[Chem.Mol | None, bool]:
    """Sanitize ``mol`` with up-front charge repair.

    Workflow:

        1. Apply :func:`fix_valence_and_charges` to the raw molecule.
        2. Run a full :func:`Chem.SanitizeMol`.  The no-implicit flag set in
           step 1 prevents RDKit from adding a compensating H to repaired
           atoms.
        3. If full sanitization still fails (e.g. a pattern we don't handle),
           fall back to partial sanitization + repair + retry so that
           existing quaternary-N handling still works.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule as returned by a supplier opened with ``sanitize=False``.

    Returns
    -------
    (mol, repaired) : tuple[Chem.Mol | None, bool]
        ``mol`` is ``None`` when the molecule cannot be sanitized even after
        repair.  ``repaired`` is True iff at least one formal charge was
        inferred.
    """
    repaired = fix_valence_and_charges(mol)

    try:
        Chem.SanitizeMol(mol)
        return mol, repaired
    except Exception:
        pass

    try:
        Chem.SanitizeMol(
            mol,
            Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
        )
        repaired = fix_valence_and_charges(mol) or repaired
        Chem.SanitizeMol(mol)
        return mol, repaired
    except Exception:
        return None, False
