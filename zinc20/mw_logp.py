"""
mw_logp.py — Shared utilities for filtering ZINC20 tranches by MW and clogP bins.

ZINC20 tranche codes are 6 characters (XXYYYY):
  - Position 0: molecular weight bin (A-K)
  - Position 1: clogP / polarity bin (A-K)

These characters are only present in the 2-char XX prefix or the full 6-char code.
The 4-char YYYY sub-code (the directory component) does NOT encode MW or clogP —
those tranches cannot be filtered by this module and are kept by default.

Exclusion semantics (vs. the allow-list in reactivity.py): with 11 valid bins (A-K)
a user typically wants to exclude 1-2 bins (e.g. the heaviest/most lipophilic), so
specifying what to *exclude* is more ergonomic than listing what to *allow*.
"""

import os
import re
import sys

VALID_MW_LOGP: set = set("ABCDEFGHIJK")  # A through K

_6CHAR_RE = re.compile(r'^([A-Z]{6})')
_4CHAR_RE = re.compile(r'^([A-Z]{4})')


def tranche_mw(code: str) -> str:
    """Return the MW bin character from a tranche code (position 0 of a 6-char code).

    Returns empty string for 4-char sub-codes or other lengths — MW is not encoded there.
    """
    if len(code) == 6:
        return code[0]
    return ""


def tranche_logp_bin(code: str) -> str:
    """Return the clogP bin character from a tranche code (position 1 of a 6-char code).

    Returns empty string for 4-char sub-codes or other lengths — clogP is not encoded there.
    """
    if len(code) == 6:
        return code[1]
    return ""


def tranche_excluded(code: str, excluded_mw: frozenset, excluded_logp: frozenset) -> bool:
    """Return True if a tranche code should be excluded based on MW or clogP bins.

    Only 6-char codes carry MW/clogP information. 4-char sub-codes and unrecognised
    codes are never excluded (returns False).
    """
    if len(code) != 6:
        return False
    if excluded_mw and code[0] in excluded_mw:
        return True
    if excluded_logp and code[1] in excluded_logp:
        return True
    return False


def add_mw_logp_args(parser) -> None:
    """Add --exclude-mw and --exclude-logp arguments to an argparse.ArgumentParser."""
    parser.add_argument(
        '--exclude-mw', default='',
        metavar='BINS',
        help="MW bin characters to exclude (position 0 of the 6-char tranche code, A-K). "
             "Accepts concatenated or comma-separated letters, e.g. 'K' or 'J,K'. "
             "Default: '' (no exclusions).",
    )
    parser.add_argument(
        '--exclude-logp', default='',
        metavar='BINS',
        help="clogP bin characters to exclude (position 1 of the 6-char tranche code, A-K). "
             "Accepts concatenated or comma-separated letters, e.g. 'K' or 'J,K'. "
             "Default: '' (no exclusions).",
    )


def parse_excluded(value: str) -> frozenset:
    """Validate and return a frozenset of excluded bin characters (A-K).

    Accepts concatenated ('JK') or comma-separated ('J,K') letters.
    Empty string returns an empty frozenset (no exclusions).
    Raises SystemExit on invalid input.
    """
    if not value:
        return frozenset()
    chars = frozenset(c.upper() for c in value.replace(',', ''))
    invalid = chars - VALID_MW_LOGP
    if invalid:
        print(
            f"[ERROR] Invalid MW/clogP bin character(s): {sorted(invalid)}. "
            f"Valid: A-K ({sorted(VALID_MW_LOGP)})",
            file=sys.stderr,
        )
        sys.exit(1)
    return chars


def filter_tranches_mw_logp(
    tranches: list, excluded_mw: frozenset, excluded_logp: frozenset
) -> list:
    """Return only tranches whose MW/clogP bins are not excluded.

    Tranches whose code length is not 6 (cannot determine MW/clogP) are kept.
    """
    if not excluded_mw and not excluded_logp:
        return tranches
    return [t for t in tranches if not tranche_excluded(t, excluded_mw, excluded_logp)]


def filter_paths_by_tranche_mw_logp(
    paths: list, excluded_mw: frozenset, excluded_logp: frozenset
) -> list:
    """Return file paths whose basename encodes a tranche not excluded by MW or clogP.

    Matches basenames starting with a 6-char tranche code (preferred) or a 4-char sub-code.
    6-char matches: excluded if MW or clogP bin is in the respective exclusion set.
    4-char matches and non-matching basenames: kept unchanged (MW/clogP not encoded there).
    """
    if not excluded_mw and not excluded_logp:
        return paths
    out = []
    for p in paths:
        basename = os.path.basename(p)
        m6 = _6CHAR_RE.match(basename)
        if m6:
            if not tranche_excluded(m6.group(1), excluded_mw, excluded_logp):
                out.append(p)
            continue
        # 4-char sub-codes and non-matching basenames: keep
        out.append(p)
    return out
