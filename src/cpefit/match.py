"""Match mapped assets against advisories; abstained assets are reported, never cleared."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from .config import Hit, evaluate_advisory
from .cpe import Wfn, parse
from .mapper import Mapper, Mapping


@dataclass(frozen=True)
class AdvisoryMatch:
    advisory_id: str
    title: str
    affected: tuple[tuple[str, tuple[Hit, ...]], ...]  # (asset id, matching entries)
    unmapped: tuple[str, ...]


def read_inventory(path: Path) -> list[tuple[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [(r["asset_id"], r["description"]) for r in csv.DictReader(fh)]
    return sorted(rows)


def map_inventory(mapper: Mapper, path: Path) -> list[tuple[str, Mapping]]:
    return [(asset_id, mapper.map_text(text)) for asset_id, text in read_inventory(path)]


def load_advisories(directory: Path) -> list[dict]:
    advisories = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob("*.json"))
    ]
    return sorted(advisories, key=lambda a: a["id"])


def asset_cpes(mapping: Mapping) -> list[Wfn]:
    names = [mapping.firmware_cpe, mapping.hardware_cpe]
    return [parse(n) for n in names if n]


def match_advisories(
    advisories: list[dict], mapped: list[tuple[str, Mapping]]
) -> list[AdvisoryMatch]:
    unmapped = tuple(sorted(a for a, m in mapped if m.status != "mapped"))
    cpes = {a: asset_cpes(m) for a, m in mapped if m.status == "mapped"}
    out = []
    for adv in sorted(advisories, key=lambda a: a["id"]):
        affected = []
        for asset_id in sorted(cpes):
            result = evaluate_advisory(adv, cpes[asset_id])
            if result.affected:
                affected.append((asset_id, result.hits))
        out.append(AdvisoryMatch(adv["id"], adv.get("title", ""), tuple(affected), unmapped))
    return out


def format_matches(matches: list[AdvisoryMatch]) -> str:
    lines: list[str] = []
    for m in matches:
        lines.append(f"{m.advisory_id}  {m.title}")
        lines.append(f"  affected ({len(m.affected)}):")
        for asset_id, hits in m.affected:
            lines.append(f"    {asset_id}  via {hits[0].describe()}")
        lines.append(f"  unmapped, not evaluated ({len(m.unmapped)}): {' '.join(m.unmapped)}")
    return "\n".join(lines)


def matches_json(matches: list[AdvisoryMatch]) -> str:
    data = [
        {
            "advisory": m.advisory_id,
            "affected": [
                {"asset_id": a, "paths": [h.describe() for h in hits]} for a, hits in m.affected
            ],
            "unmapped": list(m.unmapped),
        }
        for m in matches
    ]
    return json.dumps(data, indent=2)
