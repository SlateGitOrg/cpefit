"""Evaluate NVD-style applicability configurations against an asset's CPE names.

A node has an ``operator`` (AND or OR, default OR), an optional ``negate`` flag, ``children``
(nodes) and ``cpeMatch`` entries. A cpeMatch entry names a criteria CPE (wildcards allowed) and
optional version bounds. An advisory is a list of top-level nodes joined by OR; an asset is
affected when a node matches and at least one ``vulnerable`` entry under it matched.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .cpe import ANY, Wfn, parse
from .relate import Relation, name_relation
from .versions import compare_versions

BOUND_KEYS = (
    "versionStartIncluding",
    "versionStartExcluding",
    "versionEndIncluding",
    "versionEndExcluding",
)


class ConfigError(ValueError):
    """Raised for a malformed configuration."""


@dataclass(frozen=True)
class Hit:
    """One vulnerable cpeMatch entry that matched, with its path inside the advisory."""

    path: str
    criteria: str
    bounds: str

    def describe(self) -> str:
        suffix = f" [{self.bounds}]" if self.bounds else ""
        return f"{self.path} {self.criteria}{suffix}"


@dataclass(frozen=True)
class NodeResult:
    matched: bool
    hits: tuple[Hit, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class AdvisoryResult:
    affected: bool
    hits: tuple[Hit, ...]


def bounds_text(entry: dict) -> str:
    ops = (
        ("versionStartIncluding", ">="),
        ("versionStartExcluding", ">"),
        ("versionEndIncluding", "<="),
        ("versionEndExcluding", "<"),
    )
    return " ".join(f"{op}{entry[key]}" for key, op in ops if entry.get(key))


def version_in_bounds(version: str, entry: dict) -> bool:
    """True when the version lies inside the entry's bounds; ConfigError when it cannot be
    ordered against them (an unparseable version is never silently treated as unaffected)."""
    try:
        if entry.get("versionStartIncluding"):
            if compare_versions(version, entry["versionStartIncluding"]) < 0:
                return False
        if entry.get("versionStartExcluding"):
            if compare_versions(version, entry["versionStartExcluding"]) <= 0:
                return False
        if entry.get("versionEndIncluding"):
            if compare_versions(version, entry["versionEndIncluding"]) > 0:
                return False
        if entry.get("versionEndExcluding"):
            if compare_versions(version, entry["versionEndExcluding"]) >= 0:
                return False
    except ValueError as exc:
        raise ConfigError(f"version {version!r} is not comparable with the bounds: {exc}") from exc
    return True


def cpe_match_applies(entry: dict, cpe: Wfn) -> bool:
    """Does one cpeMatch entry apply to one concrete CPE name?"""
    try:
        criteria = parse(entry["criteria"])
    except (KeyError, ValueError) as exc:
        raise ConfigError(f"bad cpeMatch criteria: {exc}") from exc
    if any(entry.get(k) for k in BOUND_KEYS):
        if criteria["version"] is not ANY:
            raise ConfigError("version bounds need criteria with version '*'")
        version = cpe["version"]
        if not isinstance(version, str):
            return False
        rel = name_relation(criteria, {**cpe, "version": ANY})
        return rel in (Relation.EQUAL, Relation.SUPERSET) and version_in_bounds(version, entry)
    return name_relation(criteria, cpe) in (Relation.EQUAL, Relation.SUPERSET)


def evaluate_node(node: dict, cpes: Sequence[Wfn], path: str = "configurations[0]") -> NodeResult:
    op = str(node.get("operator", "OR")).upper()
    if op not in ("AND", "OR"):
        raise ConfigError(f"unknown operator {node.get('operator')!r}")
    results: list[NodeResult] = []
    for i, child in enumerate(node.get("children", [])):
        results.append(evaluate_node(child, cpes, f"{path}.children[{i}]"))
    for i, entry in enumerate(node.get("cpeMatch", [])):
        ok = any(cpe_match_applies(entry, cpe) for cpe in cpes)
        hits: tuple[Hit, ...] = ()
        if ok and entry.get("vulnerable", True):
            hits = (Hit(f"{path}.cpeMatch[{i}]", entry["criteria"], bounds_text(entry)),)
        results.append(NodeResult(ok, hits))
    if not results:
        matched, hits = False, ()
    elif op == "AND":
        matched = all(r.matched for r in results)
        hits = tuple(h for r in results for h in r.hits) if matched else ()
    else:
        matched = any(r.matched for r in results)
        hits = tuple(h for r in results if r.matched for h in r.hits)
    if node.get("negate") and results:
        return NodeResult(not matched, ())
    return NodeResult(matched, hits)


def evaluate_advisory(advisory: dict, cpes: Sequence[Wfn]) -> AdvisoryResult:
    hits: list[Hit] = []
    for i, node in enumerate(advisory.get("configurations", [])):
        res = evaluate_node(node, cpes, f"configurations[{i}]")
        if res.matched:
            hits.extend(res.hits)
    return AdvisoryResult(bool(hits), tuple(hits))
