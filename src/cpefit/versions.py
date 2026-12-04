"""Firmware version parsing and ordering."""

from __future__ import annotations

import re
from functools import cmp_to_key

_VERSION = re.compile(r"(?:(?:v|fw|firmware)[\s._-]*)*(\d+(?:\.\d+)*)([a-z]*)", re.IGNORECASE)


def parse_version(text: str) -> tuple[tuple[int, ...], str]:
    """Split a version into numeric segments and trailing letters.

    ``V``, ``FW`` and ``firmware`` prefixes are stripped; ``33.011`` becomes ``(33, 11)``.
    """
    m = _VERSION.fullmatch(text.strip())
    if not m:
        raise ValueError(f"not a firmware version: {text!r}")
    return tuple(int(s) for s in m.group(1).split(".")), m.group(2).lower()


def compare_versions(a: str, b: str) -> int:
    """Return -1, 0 or 1. Numeric segments compare as integers (missing ones count as 0),
    then trailing letters compare as strings with no letters sorting first."""
    na, la = parse_version(a)
    nb, lb = parse_version(b)
    width = max(len(na), len(nb))
    na += (0,) * (width - len(na))
    nb += (0,) * (width - len(nb))
    if na != nb:
        return -1 if na < nb else 1
    if la != lb:
        return -1 if la < lb else 1
    return 0


version_sort_key = cmp_to_key(compare_versions)


def canonical_version(text: str) -> str:
    """The version as written, minus prefixes and with lower-case trailing letters."""
    m = _VERSION.fullmatch(text.strip())
    if not m:
        raise ValueError(f"not a firmware version: {text!r}")
    return m.group(1) + m.group(2).lower()
