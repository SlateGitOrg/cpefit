"""Seeded generator for the fictional OT catalogue, inventory, labels, splits and advisories.

All vendors, products and advisories are invented. The generator uses its own splitmix64 stream
so the files it writes are byte-identical on every Python and NumPy version.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .normalise import osa_distance
from .versions import compare_versions, version_sort_key

MASK = (1 << 64) - 1

# key, display name, alias spellings (the display name is also written in inventories)
VENDORS: list[tuple[str, str, list[str]]] = [
    (
        "quillmark",
        "Quillmark Automation",
        ["QUILLMARK AUTO", "Quillmark Auto Inc", "QMK Automation"],
    ),
    ("veridane", "Veridane Controls", ["VERIDANE CTRL", "Veridane Controls GmbH"]),
    ("kestrelway", "Kestrelway Systems", ["KESTRELWAY SYS", "Kestrelway Sys Ltd", "KWY Systems"]),
    ("tarnhollow", "Tarnhollow Electric", ["TARNHOLLOW ELEC", "Tarnhollow Elec. Inc"]),
    ("pellimar", "Pellimar Instruments", ["PELLIMAR INSTR", "Pellimar"]),
    ("dunmoor", "Dunmoor Technologies", ["DUNMOOR TECH", "Dunmoor Tech GmbH"]),
    ("ostenvale", "Ostenvale Communications", ["OSTENVALE COMM", "Ostenvale Comm Ltd"]),
    ("brindlecross", "Brindlecross Industrial", ["BRINDLECROSS IND", "Brindlecross Ind. Inc"]),
    ("marrowgate", "Marrowgate Controls", ["MARROWGATE CTRL", "Marrowgate Ctrls Inc"]),
    ("sundermere", "Sundermere Automation", ["SUNDERMERE AUTO", "Sundermere Auto GmbH"]),
    ("corvane", "Corvane Systems", ["CORVANE SYS", "CVN Systems"]),
    ("wexmoor", "Wexmoor Instruments", ["WEXMOOR INSTR", "Wexmoor Instr. Ltd"]),
]
BANNED_PREFIXES = {"FW", "SW", "HW", "IO", "PN", "DP", "PLC", "HMI", "RTU", "CPU", "REV", "VER"}
LETTERS = "ABCDEFGHJKLMNPRSTUWXYZ"
EXTRAS = ["CPU", "Module", "PN/DP", "Controller", "PLC", "HMI", "Panel", "Unit", "I/O", "Ethernet"]
SITES = [
    "Intake Works",
    "Raw Water Pump Station",
    "Clearwell",
    "Reservoir 2",
    "Booster Station 4",
    "Chlorination Building",
    "Filter Gallery",
    "Lift Station 7",
    "Treatment Plant A",
    "Treatment Plant B",
    "Remote Tank 11",
    "Control Room",
]
TARGETS = {"rows": 900, "ghost": 72, "sibling": 45}
BOUND_KINDS = ("end_excl", "end_incl", "start_incl_end_excl", "start_excl_end_incl")


class Rng:
    """splitmix64: tiny, stable across platforms and Python versions."""

    def __init__(self, seed: int):
        self.state = (seed * 0x9E3779B97F4A7C15 + 0xD1B54A32D192ED03) & MASK

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def below(self, n: int) -> int:
        return self.next() % n

    def choice(self, seq):
        return seq[self.below(len(seq))]

    def chance(self, permille: int) -> bool:
        return self.below(1000) < permille

    def shuffle(self, items: list) -> None:
        for i in range(len(items) - 1, 0, -1):
            j = self.below(i + 1)
            items[i], items[j] = items[j], items[i]


@dataclass
class Model:
    vendor: str
    prefix: str
    digits: str  # digits plus an optional suffix letter, e.g. "2000E"
    line: str
    in_dictionary: bool
    sibling: bool
    fw_product: str | None = None

    @property
    def display(self) -> str:
        return f"{self.prefix}-{self.digits}"

    @property
    def product(self) -> str:
        return self.display.lower()

    @property
    def key(self) -> str:
        return (self.prefix + self.digits).lower()


@dataclass
class Line:
    id: str
    vendor: str
    ghost: bool
    sibling: bool
    models: list[Model] = field(default_factory=list)
    near: bool = False  # ghost line holding a one-digit variant of a real model


@dataclass
class Catalog:
    lines: list[Line]
    firmware: dict[tuple[str, str], list[str]]  # (vendor, fw product) -> versions
    runs_on: dict[tuple[str, str], list[str]]

    def models(self) -> list[Model]:
        return [m for line in self.lines for m in line.models]


def _versions(rng: Rng, scheme: int) -> list[str]:
    out: list[str] = []
    if scheme == 0:
        major, minor, patch = 1 + rng.below(3), rng.below(4), rng.below(3)
        for _ in range(8):
            out.append(f"{major}.{minor}.{patch}")
            step = rng.below(10)
            if step < 5:
                patch += 1 + rng.below(2)
            elif step < 8:
                minor, patch = minor + 1, 0
            else:
                major, minor, patch = major + 1, 0, 0
    elif scheme == 1:
        major, minor = 10 + rng.below(20), 1 + rng.below(40)
        for _ in range(8):
            out.append(f"{major}.{minor:03d}")
            if rng.below(10) < 7:
                minor += 1 + rng.below(20)
            else:
                major, minor = major + 1, 1 + rng.below(9)
    else:
        major, minor = 2 + rng.below(5), rng.below(6)
        for _ in range(8):
            out.append(f"{major}.{minor}")
            if rng.below(10) < 8:
                minor += 1 + rng.below(3)
            else:
                major, minor = major + 1, 0
    return sorted(set(out), key=version_sort_key)


def build_catalog(seed: int) -> Catalog:
    rng = Rng(seed)
    used_prefixes: set[str] = set()
    used_keys: set[str] = set()

    def prefix(forced: str | None = None) -> str:
        if forced:
            used_prefixes.add(forced)
            return forced
        while True:
            p = "".join(rng.choice(LETTERS) for _ in range(2 + rng.below(2)))
            if p not in BANNED_PREFIXES and p not in used_prefixes:
                used_prefixes.add(p)
                return p

    lines: list[Line] = []
    firmware: dict[tuple[str, str], list[str]] = {}
    runs_on: dict[tuple[str, str], list[str]] = {}

    def add_firmware(vendor: str, product: str, hardware: list[str], versions: list[str]) -> None:
        firmware[(vendor, product)] = versions
        runs_on[(vendor, product)] = sorted(hardware)

    for vi, (vendor, _name, _aliases) in enumerate(VENDORS):
        scheme = vi % 3
        # sibling pair line: base and base*10 share one firmware product named for the larger one
        if vi == 0:
            pfx, base = prefix("QX"), "200"
        else:
            pfx, base = prefix(), str(100 + rng.below(890))
        line = Line(f"{vendor}/{pfx}", vendor, False, True)
        small = Model(vendor, pfx, base, line.id, True, True)
        large = Model(vendor, pfx, base + "0", line.id, True, True)
        small.fw_product = large.fw_product = f"{large.product}_firmware"
        line.models = [small, large]
        used_keys.update({small.key, large.key})
        versions = (
            ["3.8.4", "4.0", "4.1.1", "4.1.2", "4.1.3", "4.2.0", "4.2.1", "5.0"]
            if vi == 0
            else _versions(rng, scheme)
        )
        add_firmware(vendor, large.fw_product, [small.product, large.product], versions)
        lines.append(line)
        # three single-model lines; every second vendor has one hardware-only line (no firmware)
        for li in range(3):
            pfx = prefix()
            while True:
                digits = str(100 + rng.below(9900))
                if li > 0 and rng.chance(250):
                    digits += rng.choice("EAS")
                if (pfx + digits).lower() not in used_keys:
                    break
            hw_only = li == 2 and vi % 2 == 0
            line = Line(f"{vendor}/{pfx}", vendor, False, False)
            model = Model(vendor, pfx, digits, line.id, True, False)
            used_keys.add(model.key)
            if not hw_only:
                model.fw_product = f"{model.product}_firmware"
                add_firmware(vendor, model.fw_product, [model.product], _versions(rng, scheme))
            line.models = [model]
            lines.append(line)
    # ghost lines: products the dictionary does not list. Every vendor gets one unrelated model;
    # every third vendor also gets a legacy variant with one more digit than one of its real models.
    dict_keys = set(used_keys)
    for vi, (vendor, _name, _aliases) in enumerate(VENDORS):
        pfx = prefix()
        while True:
            digits = str(100 + rng.below(9900))
            key = (pfx + digits).lower()
            if all(osa_distance(key, k) >= 2 for k in dict_keys | used_keys):
                break
        models = [Model(vendor, pfx, digits, "", False, False)]
        near = vi % 3 == 0
        if near:
            src = [m for ln in lines if ln.vendor == vendor and not ln.sibling for m in ln.models][
                0
            ]
            options = ((src, src.digits + str(e)) for e in range(10))
            for src, digits in options:
                key = (src.prefix + digits).lower()
                if key not in used_keys and not any(
                    len(k) == len(key) and osa_distance(k, key) == 1 for k in dict_keys
                ):
                    break
            else:
                raise AssertionError("no legacy variant found")
            models.append(Model(vendor, src.prefix, digits, "", False, False))
        line = Line(f"{vendor}/{pfx}", vendor, True, False, models, near)
        for m in models:
            m.line = line.id
            used_keys.add(m.key)
        lines.append(line)
    return Catalog(lines, firmware, runs_on)


def cpe_hw(vendor: str, product: str) -> str:
    return f"cpe:2.3:h:{vendor}:{product}:-:*:*:*:*:*:*:*"


def cpe_fw(vendor: str, product: str, version: str) -> str:
    return f"cpe:2.3:o:{vendor}:{product}:{version}:*:*:*:*:*:*:*"


def build_dictionary(cat: Catalog) -> list[dict]:
    names = {v[0]: v[1] for v in VENDORS}
    entries: list[dict] = []
    for m in cat.models():
        if m.in_dictionary:
            entries.append(
                {"cpe": cpe_hw(m.vendor, m.product), "title": f"{names[m.vendor]} {m.display}"}
            )
    for (vendor, product), versions in cat.firmware.items():
        label = product.removesuffix("_firmware").upper()
        for v in versions:
            entries.append(
                {
                    "cpe": cpe_fw(vendor, product, v),
                    "title": f"{names[vendor]} {label} firmware {v}",
                    "runs_on": cat.runs_on[(vendor, product)],
                }
            )
    entries.sort(key=lambda e: e["cpe"])
    return entries


def _bump(version: str, existing: set[str]) -> str:
    parts = version.split(".")
    width = len(parts[-1])
    last = int(parts[-1])
    while True:
        last += 1
        cand = ".".join([*parts[:-1], str(last).zfill(width)])
        if cand not in existing:
            return cand


def _version_text(rng: Rng, v: str) -> str:
    return rng.choice(
        ["FW {v}", "V{v}", "firmware {v}", "{v}", "FW V{v}", "v{v}", "FW: {v}"]
    ).format(v=v)


def _model_text(rng: Rng, m: Model) -> str:
    style = rng.below(10)
    if style < 5:
        return f"{m.prefix}-{m.digits}"
    if style < 7:
        return f"{m.prefix} {m.digits}"
    return f"{m.prefix}{m.digits}"


def _typo_vendor(rng: Rng, text: str) -> str:
    head, _, tail = text.partition(" ")
    if len(head) < 6:
        return text
    i = 1 + rng.below(len(head) - 2)
    if rng.below(2):
        head = head[:i] + head[i + 1 :]
    else:
        swap = "x" if head[i].lower() != "x" else "z"
        head = head[:i] + (swap.upper() if head[i].isupper() else swap) + head[i + 1 :]
    return f"{head} {tail}".rstrip()


def _typo_model(rng: Rng, m: Model, forbidden: set[str]) -> str | None:
    digits = list(m.digits)
    idx = [i for i, c in enumerate(digits) if c.isdigit()]
    for _ in range(8):
        i = rng.choice(idx)
        new = str((int(digits[i]) + 1 + rng.below(8)) % 10)
        d2 = digits[:i] + [new] + digits[i + 1 :]
        key = (m.prefix + "".join(d2)).lower()
        if key not in forbidden:
            return f"{m.prefix}-{''.join(d2)}"
    return None


def split_lines(cat: Catalog, seed: int) -> dict[str, str]:
    """Assign whole product lines to train/validation/test (60/20/20), stratified by kind."""
    rng = Rng(seed + 1)
    out: dict[str, str] = {}
    groups = {
        "sibling": [ln for ln in cat.lines if ln.sibling],
        "single": [ln for ln in cat.lines if not ln.sibling and not ln.ghost],
        "ghost_far": [ln for ln in cat.lines if ln.ghost and not ln.near],
        "ghost_near": [ln for ln in cat.lines if ln.ghost and ln.near],
    }
    for name in sorted(groups):
        group = sorted(groups[name], key=lambda ln: ln.id)
        rng.shuffle(group)
        n = len(group)
        n_train, n_val = round(0.6 * n), round(0.2 * n)
        for i, ln in enumerate(group):
            out[ln.id] = "train" if i < n_train else "validation" if i < n_train + n_val else "test"
    return out


def build_inventory(cat: Catalog, seed: int) -> tuple[list[dict], list[dict]]:
    rng = Rng(seed + 2)
    names = {v[0]: [v[1], *v[2]] for v in VENDORS}
    splits = split_lines(cat, seed)
    models = cat.models()
    singles = [m for m in models if m.in_dictionary and not m.sibling]
    siblings = [m for m in models if m.sibling]
    ghosts = [m for m in models if not m.in_dictionary]
    all_keys = {m.key for m in models}
    plan: list[tuple[str, Model]] = []
    n_ghost, n_sib = TARGETS["ghost"], TARGETS["sibling"]
    plan += [("ghost", ghosts[i % len(ghosts)]) for i in range(n_ghost)]
    plan += [("sibling", siblings[i % len(siblings)]) for i in range(n_sib)]
    plan += [("normal", rng.choice(singles)) for _ in range(TARGETS["rows"] - n_ghost - n_sib)]
    rng.shuffle(plan)
    rows: list[dict] = []
    labels: list[dict] = []
    for idx, (kind, m) in enumerate(plan, start=1):
        asset_id = f"A{idx:04d}"
        vendor_name = rng.choice(names[m.vendor])
        typo = "none"
        if rng.chance(60):
            vendor_name, typo = _typo_vendor(rng, vendor_name), "vendor"
        model_txt = _model_text(rng, m)
        if kind == "normal" and rng.chance(80):
            alt = _typo_model(rng, m, all_keys)
            if alt:
                model_txt, typo = alt, "model"
        version = None
        if m.fw_product or kind == "ghost":
            known = cat.firmware.get((m.vendor, m.fw_product), []) if m.fw_product else []
            if known and rng.chance(850):
                version = rng.choice(known)
            elif known:
                version = _bump(rng.choice(known), set(known))
            else:
                version = f"{2 + rng.below(4)}.{rng.below(10)}.{rng.below(10)}"
        extras = [rng.choice(EXTRAS) for _ in range([0, 0, 0, 1, 1, 1, 1, 1, 2, 2][rng.below(10)])]
        parts = [vendor_name, model_txt] if not rng.chance(100) else [model_txt, vendor_name]
        parts += extras
        if version:
            parts.append(_version_text(rng, version))
        if rng.chance(120):
            parts.append(
                rng.choice(["Rev. {r}", "REV {r}", "Rev {r}"]).format(r=rng.choice("ABCD"))
            )
        text = " ".join(parts)
        if rng.chance(200):
            text = text.lower()
        rows.append(
            {
                "asset_id": asset_id,
                "site": rng.choice(SITES),
                "source": rng.choice(["netmon", "spreadsheet"]),
                "description": text,
            }
        )
        in_dict = m.in_dictionary
        labels.append(
            {
                "asset_id": asset_id,
                "in_dictionary": "true" if in_dict else "false",
                "vendor": m.vendor,
                "model": m.display,
                "hardware_cpe": cpe_hw(m.vendor, m.product) if in_dict else "",
                "firmware_cpe": (
                    cpe_fw(m.vendor, m.fw_product, version) if in_dict and m.fw_product else ""
                ),
                "version": version if in_dict and version else "",
                "split": splits[m.line],
                "line": m.line,
                "sibling_near_collision": "true" if kind == "sibling" else "false",
                "typo": typo,
            }
        )
    return rows, labels


# ---- advisories ---------------------------------------------------------------------------


def _entry(vendor: str, product: str, kind: str, versions: list[str]) -> dict:
    entry = {"criteria": f"cpe:2.3:o:{vendor}:{product}:*:*:*:*:*:*:*:*", "vulnerable": True}
    n = len(versions)
    lo, hi, hi2 = versions[n // 4], versions[n // 2], versions[(3 * n) // 4]
    if kind == "end_excl":
        entry["versionEndExcluding"] = hi
    elif kind == "end_incl":
        entry["versionEndIncluding"] = hi
    elif kind == "start_incl_end_excl":
        entry["versionStartIncluding"], entry["versionEndExcluding"] = lo, hi2
    else:
        entry["versionStartExcluding"], entry["versionEndIncluding"] = lo, hi2
    return entry


def _in_range(version: str, entry: dict) -> bool:
    """Independent re-statement of the four bound types, used only for ground truth."""
    ok = True
    if "versionStartIncluding" in entry:
        ok &= compare_versions(version, entry["versionStartIncluding"]) >= 0
    if "versionStartExcluding" in entry:
        ok &= compare_versions(version, entry["versionStartExcluding"]) > 0
    if "versionEndIncluding" in entry:
        ok &= compare_versions(version, entry["versionEndIncluding"]) <= 0
    if "versionEndExcluding" in entry:
        ok &= compare_versions(version, entry["versionEndExcluding"]) < 0
    return ok


def _or(*entries: dict, negate: bool = False) -> dict:
    return {"operator": "OR", "negate": negate, "cpeMatch": list(entries)}


def build_advisories(cat: Catalog, labels: list[dict]) -> tuple[list[dict], dict[str, list[str]]]:
    """Twenty advisories plus the ground-truth affected assets, computed from the specs."""
    fw_rows = Counter(lab["firmware_cpe"].split(":")[4] for lab in labels if lab["firmware_cpe"])
    hw_rows = Counter(lab["hardware_cpe"].split(":")[4] for lab in labels if lab["hardware_cpe"])

    def pool(m: Model) -> list[str]:
        """Versions seen on assets running this firmware (so bounds cut through real data)."""
        seen = {
            lab["version"]
            for lab in labels
            if lab["firmware_cpe"] and lab["firmware_cpe"].split(":")[4] == m.fw_product
        }
        ordered = sorted(seen, key=version_sort_key)
        return ordered if len(ordered) >= 5 else cat.firmware[(m.vendor, m.fw_product)]

    def fw(m: Model, kind: str) -> tuple[str, str, str, list[str]]:
        return (m.vendor, m.fw_product, kind, pool(m))

    sib_ranked = sorted(
        (ln.models[1] for ln in cat.lines if ln.sibling),
        key=lambda m: (-hw_rows[m.product], m.line),
    )
    singles = sorted(
        (
            m
            for ln in cat.lines
            if not ln.sibling and not ln.ghost
            for m in ln.models
            if m.fw_product
        ),
        key=lambda m: (-fw_rows[m.fw_product], m.product),
    )
    hw_only = sorted(
        (
            m
            for ln in cat.lines
            if not ln.sibling and not ln.ghost
            for m in ln.models
            if not m.fw_product
        ),
        key=lambda m: (-hw_rows[m.product], m.product),
    )
    specs: list[dict] = []
    for i, kind in enumerate(BOUND_KINDS):  # 001-004 one product, each bound type
        specs.append({"type": "fw", "products": [fw(singles[i], kind)]})
    for big, kind in ((sib_ranked[4], "end_excl"), (sib_ranked[5], "start_incl_end_excl")):
        specs.append({"type": "fw", "products": [fw(big, kind)]})  # 005-006 shared firmware
    for m in (singles[4], singles[5]):  # 007-008 one exact version, the most common on assets
        versions = pool(m)
        seen = {
            v: sum(
                1
                for lab in labels
                if lab["version"] == v and lab["firmware_cpe"].split(":")[4] == m.fw_product
            )
            for v in versions
        }
        pick = max(versions, key=lambda v: (seen[v], -versions.index(v)))
        specs.append(
            {"type": "exact", "vendor": m.vendor, "product": m.fw_product, "version": pick}
        )
    for big, kind in zip(sib_ranked[:4], BOUND_KINDS, strict=True):  # 009-012 firmware AND hardware
        specs.append({"type": "fw_hw", "products": [fw(big, kind)], "hw": big})
    big = sib_ranked[0]  # 013 firmware unless on the larger sibling (negate node)
    specs.append({"type": "fw_not_hw", "products": [fw(big, "end_incl")], "hw": big})
    specs.append({"type": "hw", "hw": hw_only[0]})  # 014
    specs.append({"type": "hw", "hw": singles[6]})  # 015
    for i in range(3):  # 016-018 two products of one vendor each
        a, b = singles[7 + i * 2], singles[8 + i * 2]
        specs.append(
            {
                "type": "fw",
                "products": [fw(a, BOUND_KINDS[i]), fw(b, BOUND_KINDS[(i + 2) % 4])],
            }
        )
    specs.append({"type": "fw", "products": [fw(sib_ranked[6], "start_excl_end_incl")]})  # 019
    specs.append({"type": "fw", "products": [fw(singles[13], "end_incl")]})  # 020

    advisories: list[dict] = []
    truth: dict[str, list[str]] = {}
    for n, spec in enumerate(specs, start=1):
        adv_id = f"DEMO-ICSA-26-{n:03d}"
        kind = spec["type"]
        entries = [_entry(v, p, k, vs) for v, p, k, vs in spec.get("products", [])]
        if kind == "fw":
            nodes = [_or(*entries)]
            title = "Authentication bypass in controller firmware"
        elif kind == "exact":
            e = {
                "criteria": cpe_fw(spec["vendor"], spec["product"], spec["version"]),
                "vulnerable": True,
            }
            entries, nodes, title = [e], [_or(e)], "Hard-coded credential in one firmware build"
        elif kind == "hw":
            hw = spec["hw"]
            e = {"criteria": cpe_hw(hw.vendor, hw.product), "vulnerable": True}
            entries, nodes, title = [e], [_or(e)], "Debug port left enabled on the hardware"
        else:
            hw = spec["hw"]
            hw_entry = {"criteria": cpe_hw(hw.vendor, hw.product), "vulnerable": False}
            second = _or(hw_entry, negate=kind == "fw_not_hw")
            nodes = [
                {"operator": "AND", "negate": False, "children": [_or(*entries), second]},
            ]
            title = (
                "Memory corruption in firmware, larger model only"
                if kind == "fw_hw"
                else "Memory corruption in firmware, every model except the larger one"
            )
        advisories.append(
            {
                "id": adv_id,
                "title": title,
                "description": "Fictional advisory used to exercise the matcher.",
                "published": f"2026-{1 + (n - 1) % 9:02d}-{10 + n:02d}",
                "configurations": nodes,
            }
        )
        affected: list[str] = []
        for lab in labels:
            if lab["in_dictionary"] != "true":
                continue
            fw_prod = lab["firmware_cpe"].split(":")[4] if lab["firmware_cpe"] else None
            ver = lab["version"]
            hw_prod = lab["hardware_cpe"].split(":")[4]
            hit = False
            if kind in ("fw", "fw_hw", "fw_not_hw"):
                fw_ok = any(
                    fw_prod == p and lab["vendor"] == v and _in_range(ver, e)
                    for (v, p, _k, _vs), e in zip(spec["products"], entries, strict=True)
                )
                if kind == "fw":
                    hit = fw_ok
                elif kind == "fw_hw":
                    hit = fw_ok and hw_prod == spec["hw"].product
                else:
                    hit = fw_ok and hw_prod != spec["hw"].product
            elif kind == "exact":
                hit = fw_prod == spec["product"] and compare_versions(ver, spec["version"]) == 0
            else:
                hit = hw_prod == spec["hw"].product
            if hit:
                affected.append(lab["asset_id"])
        truth[adv_id] = sorted(affected)
    return advisories, truth


def write_all(out: Path, seed: int = 9) -> None:
    cat = build_catalog(seed)
    dictionary = build_dictionary(cat)
    rows, labels = build_inventory(cat, seed)
    advisories, truth = build_advisories(cat, labels)
    out.mkdir(parents=True, exist_ok=True)
    (out / "advisories").mkdir(exist_ok=True)

    def dump(path: Path, obj) -> None:
        path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

    dump(out / "cpe_dictionary.json", dictionary)
    dump(out / "vendor_aliases.json", {k: [n, *a] for k, n, a in VENDORS})
    dump(out / "advisory_truth.json", truth)
    split_map = split_lines(cat, seed)
    by_split: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for line_id in sorted(split_map):
        by_split[split_map[line_id]].append(line_id)
    dump(out / "splits.json", by_split)
    for adv in advisories:
        dump(out / "advisories" / f"{adv['id']}.json", adv)
    for name, data in (("inventory.csv", rows), ("labels.csv", labels)):
        with (out / name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
