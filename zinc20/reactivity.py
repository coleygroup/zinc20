"""
reactivity.py — Shared utilities for filtering ZINC20 tranches by reactivity level.

ZINC20 tranche codes are 6 characters (XXYYYY). The 3rd character (index 2) encodes
reactivity. Tranche codes may appear as:
  - 6-char full code  (e.g. BEEDRO): reactivity = code[2] -> 'E'
  - 4-char sub-code   (e.g. EDRO, the YYYY directory component): reactivity = code[0] -> 'E'

Known reactivity levels (README / files.docking.org):
  A = anodyne
  B = bother (e.g. chromophores)
  C = clean (PAINS ok)
  E = mild reactivity ok
  G = reactive ok
  I = hot chemistry ok
"""

import os
import re

VALID_REACTIVITY: set = set("ABCEGI")
DEFAULT_REACTIVITY: str = "ABC"

_6CHAR_RE = re.compile(r'^([A-Z]{6})')
_4CHAR_RE = re.compile(r'^([A-Z]{4})')


def tranche_reactivity(code: str) -> str:
    """Return the reactivity character from a tranche code.

    Handles both representations:
      6-char full code (BEEDRO) -> code[2] = 'E'
      4-char sub-code  (EDRO)   -> code[0] = 'E'
    Returns empty string if the code length is unrecognised.
    """
    if len(code) == 6:
        return code[2]
    if len(code) == 4:
        return code[0]
    return ""


def add_reactivity_arg(parser) -> None:
    """Add --reactivity argument to an argparse.ArgumentParser."""
    parser.add_argument(
        '--reactivity', default=DEFAULT_REACTIVITY,
        metavar='LEVELS',
        help="Allowed reactivity levels (3rd character of the 6-char tranche code). "
             "Pass any combination of A B C E G I, e.g. 'ABC' or 'ABCE'. "
             "Default: %(default)s (anodyne + bother + clean). "
             "Reactivity key: A=anodyne, B=bother, C=clean, E=mild, G=reactive, I=hot.",
    )


def parse_reactivity(value: str) -> set:
    """Validate and return a set of allowed reactivity characters.

    Raises SystemExit (via argparse-style message) on invalid input.
    """
    allowed = set(value.upper())
    invalid = allowed - VALID_REACTIVITY
    if invalid:
        import sys
        print(
            f"[ERROR] Invalid reactivity level(s): {sorted(invalid)}. "
            f"Valid: {sorted(VALID_REACTIVITY)}",
            file=sys.stderr,
        )
        sys.exit(1)
    return allowed


def filter_tranches(tranches: list, allowed: set) -> list:
    """Return only tranches whose reactivity level is in allowed."""
    return [t for t in tranches if tranche_reactivity(t) in allowed]


def filter_paths_by_tranche_reactivity(paths: list, allowed: set) -> list:
    """Return file paths whose basename encodes an allowed reactivity level.

    Matches basenames starting with a 6-char tranche code (preferred) or a 4-char
    sub-code. Files whose basename doesn't match either pattern are kept unchanged.
    """
    out = []
    for p in paths:
        basename = os.path.basename(p)
        m6 = _6CHAR_RE.match(basename)
        if m6:
            if tranche_reactivity(m6.group(1)) in allowed:
                out.append(p)
            continue
        m4 = _4CHAR_RE.match(basename)
        if m4:
            if tranche_reactivity(m4.group(1)) in allowed:
                out.append(p)
            continue
        out.append(p)
    return out
