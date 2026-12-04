"""CPE 2.3 formatted strings and well-formed names (WFN).

A WFN is a dict with the eleven attributes in ``ATTRS``. Each value is ``Logical.ANY``,
``Logical.NA`` or a string. Inside a string, ``.``, ``-`` and ``_`` are plain characters, every
other punctuation character is backslash-quoted, and an unquoted ``*`` or ``?`` is a wildcard
(allowed only at the start or end of the value). The one string that starts with a quote and is
a bare hyphen, ``\\-``, is the literal hyphen as a whole value (a bare ``-`` means NA).
"""

from __future__ import annotations

import re
import string
from enum import Enum

ATTRS = (
    "part",
    "vendor",
    "product",
    "version",
    "update",
    "edition",
    "language",
    "sw_edition",
    "target_sw",
    "target_hw",
    "other",
)
PARTS = ("a", "o", "h")
PLAIN = set(string.ascii_letters + string.digits + "_.-")
QUOTABLE = set(string.punctuation)


class Logical(Enum):
    ANY = "ANY"
    NA = "NA"

    def __repr__(self) -> str:
        return self.value


ANY = Logical.ANY
NA = Logical.NA

Value = Logical | str
Wfn = dict[str, Value]


class CpeError(ValueError):
    """Raised for a string that is not a valid CPE 2.3 name."""


def split_components(fs: str) -> list[str]:
    """Split on unescaped colons, keeping backslash pairs intact."""
    parts: list[str] = []
    cur: list[str] = []
    i = 0
    while i < len(fs):
        c = fs[i]
        if c == "\\":
            if i + 1 >= len(fs):
                raise CpeError("dangling backslash at end of string")
            cur.append(fs[i : i + 2])
            i += 2
            continue
        if c == ":":
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    parts.append("".join(cur))
    return parts


_BODY_TOKEN = re.compile(r"[A-Za-z0-9_.\-]|\\[!-/:-@\[-`{-~]")
_LEAD = re.compile(r"\*|\?+")


def _scan_value(raw: str, attr: str) -> str:
    """Validate a string value (formatted or WFN form) and return its canonical WFN form."""
    if raw == "":
        raise CpeError(f"{attr}: empty component")
    if raw == "\\-":
        return raw
    if set(raw) == {"?"}:
        return raw
    pos = 0
    lead = _LEAD.match(raw)
    if lead:
        pos = lead.end()
    body_start = pos
    out: list[str] = []
    while pos < len(raw):
        m = _BODY_TOKEN.match(raw, pos)
        if not m:
            break
        tok = m.group()
        out.append(tok[1] if tok in ("\\.", "\\-", "\\_") else tok)
        pos = m.end()
    if pos < len(raw):
        trail = _LEAD.fullmatch(raw, pos)
        if not trail:
            c = raw[pos]
            if c in "*?":
                raise CpeError(
                    f"{attr}: unquoted wildcard {c!r} at position {pos} is only allowed at the "
                    "start or end of a value"
                )
            if c == "\\":
                raise CpeError(f"{attr}: backslash at position {pos} must quote a punctuation mark")
            raise CpeError(f"{attr}: character {c!r} at position {pos} must be backslash-quoted")
    if pos == body_start:
        raise CpeError(f"{attr}: wildcards need at least one literal character next to them")
    body = "".join(out)
    if body == "-" and body_start == 0 and pos == len(raw):
        raise CpeError(f"{attr}: a bare '-' means NA and cannot be a string value")
    return raw[:body_start] + body + raw[pos:]


def parse_value(raw: str, attr: str) -> Value:
    if raw == "*":
        return ANY
    if raw == "-" and attr != "part":
        return NA
    value = _scan_value(raw, attr)
    if attr == "part" and value not in PARTS:
        raise CpeError("part: must be one of 'a', 'o', 'h' or '*'")
    return value


def parse(fs: str) -> Wfn:
    """Parse a CPE 2.3 formatted string into a WFN, raising CpeError with a reason."""
    parts = split_components(fs)
    if parts[0] != "cpe" or len(parts) < 2 or parts[1] != "2.3":
        raise CpeError("must start with 'cpe:2.3:'")
    comps = parts[2:]
    if len(comps) != len(ATTRS):
        raise CpeError(f"expected 13 components, found {len(parts)}")
    return {attr: parse_value(raw, attr) for attr, raw in zip(ATTRS, comps, strict=True)}


def bind_value(value: Value, attr: str = "value") -> str:
    if value is ANY:
        return "*"
    if value is NA:
        return "-"
    if not isinstance(value, str):
        raise CpeError(f"{attr}: unsupported value {value!r}")
    if _scan_value(value, attr) != value:
        raise CpeError(f"{attr}: {value!r} is not in canonical WFN form")
    if attr == "part" and value not in PARTS:
        raise CpeError("part: must be one of 'a', 'o', 'h' or '*'")
    return value


def bind(wfn: Wfn) -> str:
    """Bind a WFN to a CPE 2.3 formatted string (the inverse of ``parse``)."""
    return "cpe:2.3:" + ":".join(bind_value(wfn[a], a) for a in ATTRS)


def make(part: str, vendor: str, product: str, version: Value = ANY, **rest: Value) -> Wfn:
    """Build a WFN with ANY for every attribute that is not given."""
    wfn: Wfn = dict.fromkeys(ATTRS, ANY)
    wfn.update(part=part, vendor=vendor, product=product, version=version)
    wfn.update(rest)
    bind(wfn)
    return wfn


def has_wildcard(value: Value) -> bool:
    """True when a string contains an unquoted ``*`` or ``?``."""
    if not isinstance(value, str):
        return False
    i = 0
    while i < len(value):
        if value[i] == "\\":
            i += 2
            continue
        if value[i] in "*?":
            return True
        i += 1
    return False


def unquote(value: str) -> str:
    return re.sub(r"\\(.)", r"\1", value, flags=re.S)


def wildcard_regex(pattern: str) -> re.Pattern[str]:
    out: list[str] = []
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if c == "\\" and i + 1 < len(pattern):
            out.append(re.escape(pattern[i + 1]))
            i += 2
            continue
        out.append(".*" if c == "*" else "." if c == "?" else re.escape(c))
        i += 1
    return re.compile("".join(out), re.IGNORECASE | re.DOTALL)
