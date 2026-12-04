"""NISTIR 7696 name matching: attribute and name relations between two WFNs."""

from __future__ import annotations

from enum import Enum

from .cpe import ANY, ATTRS, NA, Value, Wfn, has_wildcard, unquote, wildcard_regex


class Relation(Enum):
    EQUAL = "EQUAL"
    SUBSET = "SUBSET"
    SUPERSET = "SUPERSET"
    DISJOINT = "DISJOINT"
    UNDEFINED = "UNDEFINED"


def attribute_relation(source: Value, target: Value) -> Relation:
    """Relation of the source attribute value to the target attribute value."""
    if isinstance(target, str) and has_wildcard(target):
        return Relation.UNDEFINED
    if source is ANY:
        return Relation.EQUAL if target is ANY else Relation.SUPERSET
    if source is NA:
        if target is ANY:
            return Relation.SUBSET
        return Relation.EQUAL if target is NA else Relation.DISJOINT
    if not isinstance(source, str):
        raise TypeError(f"unexpected attribute value {source!r}")
    if target is ANY:
        return Relation.SUBSET
    if target is NA:
        return Relation.DISJOINT
    if not isinstance(target, str):
        raise TypeError(f"unexpected attribute value {target!r}")
    if has_wildcard(source):
        matched = wildcard_regex(source).fullmatch(unquote(target))
        return Relation.SUPERSET if matched else Relation.DISJOINT
    same = unquote(source).casefold() == unquote(target).casefold()
    return Relation.EQUAL if same else Relation.DISJOINT


def name_relation(source: Wfn, target: Wfn) -> Relation:
    """Relation of the source name to the target name, from the per-attribute relations."""
    rels = [attribute_relation(source[a], target[a]) for a in ATTRS]
    if Relation.DISJOINT in rels:
        return Relation.DISJOINT
    if all(r is Relation.EQUAL for r in rels):
        return Relation.EQUAL
    if all(r in (Relation.SUBSET, Relation.EQUAL) for r in rels):
        return Relation.SUBSET
    if all(r in (Relation.SUPERSET, Relation.EQUAL) for r in rels):
        return Relation.SUPERSET
    return Relation.UNDEFINED


def attribute_table(source: Wfn, target: Wfn) -> list[tuple[str, Relation]]:
    return [(a, attribute_relation(source[a], target[a])) for a in ATTRS]
