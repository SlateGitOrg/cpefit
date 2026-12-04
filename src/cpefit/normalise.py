"""Text normalisation for inventory descriptions: vendor, model and version extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass

LEGAL_SUFFIXES = frozenset({"inc", "gmbh", "ltd", "llc", "corp", "co", "ag", "sa"})
ABBREVIATIONS = {
    "ctrl": "controls",
    "ctrls": "controls",
    "ctl": "controls",
    "auto": "automation",
    "sys": "systems",
    "elec": "electric",
    "tech": "technologies",
    "comm": "communications",
    "comms": "communications",
    "instr": "instruments",
    "ind": "industrial",
}

_TOKEN = re.compile(r"[a-z0-9]+")

# Ordered version patterns; the first version hit wins. Spans of every hit are blanked out so the
# model extractor never sees them.
_FW_KEYWORD = re.compile(r"\b(?:fw|firmware)[\s:._-]*v?\s*(\d+(?:\.\d+)*[a-z]?)(?![a-z0-9])", re.I)
_V_PREFIX = re.compile(r"\bv(?:er(?:sion)?)?\.?\s*(\d+(?:\.\d+)*[a-z]?)(?![a-z0-9])", re.I)
_BARE_DOTTED = re.compile(r"(?<![\w.])(\d+(?:\.\d+)+[a-z]?)(?![\w.])", re.I)
_REVISION = re.compile(r"\brev(?:ision)?\.?\s*([a-z])\b", re.I)

_MODEL_JOINED = re.compile(r"[a-z]{1,4}\d{2,5}[a-z]{0,2}")
_MODEL_PREFIX = re.compile(r"[a-z]{1,4}")
_MODEL_DIGITS = re.compile(r"\d{2,5}[a-z]{0,2}")


@dataclass(frozen=True)
class VersionInfo:
    version: str | None
    hw_revision: str | None
    remainder: str


def tokens(text: str) -> list[str]:
    """Lower-case alphanumeric tokens with abbreviations expanded and legal suffixes dropped."""
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        tok = ABBREVIATIONS.get(tok, tok)
        if tok not in LEGAL_SUFFIXES:
            out.append(tok)
    return out


def extract_version(text: str) -> VersionInfo:
    """Pull the firmware version and hardware revision out of free text.

    Patterns, in order: ``FW 33.011`` / ``firmware 4.1``, ``V2.9.4``, a bare dotted number;
    ``Rev. B`` is a hardware revision, not a version.
    """
    version: str | None = None
    revision: str | None = None
    remainder = text
    for pattern in (_FW_KEYWORD, _V_PREFIX, _REVISION, _BARE_DOTTED):
        m = pattern.search(remainder)
        if not m:
            continue
        if pattern is _REVISION:
            revision = m.group(1).upper()
        elif version is None:
            version = m.group(1).lower()
        else:
            continue
        remainder = remainder[: m.start()] + " " + remainder[m.end() :]
    return VersionInfo(version, revision, remainder)


def model_key(text: str) -> str:
    """Hyphen- and space-insensitive key: ``QX-2000`` and ``QX 2000`` both give ``qx2000``."""
    return "".join(_TOKEN.findall(text.lower()))


def extract_model_key(toks: list[str]) -> str | None:
    """First token (or letters-then-digits token pair) that looks like a model number."""
    for i, tok in enumerate(toks):
        if _MODEL_JOINED.fullmatch(tok):
            return tok
        if (
            _MODEL_PREFIX.fullmatch(tok)
            and i + 1 < len(toks)
            and _MODEL_DIGITS.fullmatch(toks[i + 1])
        ):
            return tok + toks[i + 1]
    return None


def osa_distance(a: str, b: str) -> int:
    """Optimal string alignment distance: insert, delete, substitute, swap adjacent."""
    rows = [list(range(len(b) + 1))]
    for i in range(1, len(a) + 1):
        row = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            row[j] = min(rows[i - 1][j] + 1, row[j - 1] + 1, rows[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                row[j] = min(row[j], rows[i - 2][j - 2] + 1)
        rows.append(row)
    return rows[-1][-1]


@dataclass(frozen=True)
class Vendor:
    key: str
    match: float  # 1.0 for an exact alias match, 0.5 for a one-typo match on the name head


class AliasTable:
    """Vendor alias table: maps normalised alias token sequences to a CPE vendor key."""

    def __init__(self, aliases: dict[str, list[str]]):
        self.aliases = {k: list(v) for k, v in sorted(aliases.items())}
        seqs: dict[tuple[str, ...], str] = {}
        for key, names in self.aliases.items():
            for name in [key, *names]:
                seqs.setdefault(tuple(tokens(name)), key)
        self._seqs = seqs
        self._by_len = sorted(seqs, key=lambda s: (-len(s), s))
        self._heads = {seq[0]: key for seq, key in sorted(seqs.items()) if seq and len(seq[0]) >= 5}

    def resolve(self, toks: list[str]) -> tuple[Vendor | None, list[str]]:
        """Find the vendor in a token list and return it with the tokens left over."""
        for seq in self._by_len:
            n = len(seq)
            for i in range(len(toks) - n + 1):
                if tuple(toks[i : i + n]) == seq:
                    return Vendor(self._seqs[seq], 1.0), toks[:i] + toks[i + n :]
        for i, tok in enumerate(toks):
            for head, key in self._heads.items():
                if len(tok) >= 5 and osa_distance(tok, head) <= 1:
                    return Vendor(key, 0.5), toks[:i] + toks[i + 1 :]
        return None, toks


@dataclass(frozen=True)
class ParsedRow:
    text: str
    vendor: Vendor | None
    model_key: str | None
    version: str | None
    hw_revision: str | None
    tokens: tuple[str, ...]  # tokens left after vendor and version are removed


def parse_row(text: str, table: AliasTable) -> ParsedRow:
    info = extract_version(text)
    vendor, rest = table.resolve(tokens(info.remainder))
    return ParsedRow(
        text, vendor, extract_model_key(rest), info.version, info.hw_revision, tuple(rest)
    )
