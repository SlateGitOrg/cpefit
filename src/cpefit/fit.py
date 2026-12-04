"""Training, threshold calibration and held-out evaluation for the mapper."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .catalog import Dictionary
from .mapper import FEATURES, Mapper, Prediction, fit_logistic
from .normalise import AliasTable, parse_row
from .stress import ambiguous_ghosts

TARGET_PRECISION = 0.97
TABLE_THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.999)


@dataclass(frozen=True)
class Row:
    asset_id: str
    text: str
    label: dict[str, str]

    @property
    def in_dictionary(self) -> bool:
        return self.label["in_dictionary"] == "true"


@dataclass(frozen=True)
class Metrics:
    rows: int
    in_dictionary: int
    mapped: int
    correct: int
    ghost_rows: int
    ghost_mapped: int

    @property
    def precision(self) -> float:
        return self.correct / self.mapped if self.mapped else 1.0

    @property
    def coverage(self) -> float:
        return (self.mapped - self.ghost_mapped) / self.in_dictionary if self.in_dictionary else 0.0


@dataclass(frozen=True)
class FitReport:
    threshold: float
    validation_table: list[tuple[float, Metrics]]
    validation: Metrics
    test: Metrics
    baseline: Metrics
    weights: dict[str, float]
    bias: float
    split_rows: dict[str, int]
    injected: int = 0  # ambiguous look-alike rows added to the validation split (see stress.py)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(data_dir: Path) -> list[Row]:
    with (data_dir / "inventory.csv").open(newline="", encoding="utf-8") as fh:
        inventory = {r["asset_id"]: r["description"] for r in csv.DictReader(fh)}
    with (data_dir / "labels.csv").open(newline="", encoding="utf-8") as fh:
        labels = {r["asset_id"]: r for r in csv.DictReader(fh)}
    return [Row(a, inventory[a], labels[a]) for a in sorted(inventory)]


def is_correct(row: Row, hardware: str | None, firmware: str | None) -> bool:
    if not row.in_dictionary:
        return False
    return hardware == row.label["hardware_cpe"] and (firmware or "") == row.label["firmware_cpe"]


def evaluate(mapper: Mapper, rows: list[Row], preds: list[Prediction], threshold: float) -> Metrics:
    probe = Mapper(mapper.dictionary, mapper.aliases, mapper.weights, mapper.bias, threshold)
    mapped = correct = ghost_mapped = 0
    for row, pred in zip(rows, preds, strict=True):
        m = probe.decide(pred)
        if m.status != "mapped":
            continue
        mapped += 1
        if not row.in_dictionary:
            ghost_mapped += 1
        elif is_correct(row, m.hardware_cpe, m.firmware_cpe):
            correct += 1
    return Metrics(
        len(rows),
        sum(r.in_dictionary for r in rows),
        mapped,
        correct,
        sum(not r.in_dictionary for r in rows),
        ghost_mapped,
    )


def baseline_metrics(mapper: Mapper, rows: list[Row]) -> Metrics:
    """Always answer with the best trigram-cosine candidate; nothing is ever withheld."""
    correct = 0
    for row in rows:
        best = mapper.best_by_cosine(row.text)
        if best is None:
            continue
        product, version = best
        fw = product.firmware_cpe(version) if version and product.fw_product else None
        correct += is_correct(row, product.hardware_cpe, fw)
    ghosts = sum(not r.in_dictionary for r in rows)
    return Metrics(
        len(rows), sum(r.in_dictionary for r in rows), len(rows), correct, ghosts, ghosts
    )


def choose_threshold(scores: list[float], correct: list[bool], target: float) -> float:
    """Lowest score whose precision (rows scoring at least that much) reaches the target.

    Returns a value above every score (so nothing maps) when no threshold reaches it.
    """
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    best = None
    hits = seen = 0
    i = 0
    while i < len(order):
        s = scores[order[i]]
        while i < len(order) and scores[order[i]] == s:
            hits += correct[order[i]]
            seen += 1
            i += 1
        if s > 0 and hits / seen >= target:
            best = s
    if best is None:
        return 1.0 + 1e-9
    rounded = math.floor(best * 1e10 + 1e-6) / 1e10  # absorbs float error such as 0.57 * 1e10
    return rounded if rounded <= best else math.floor(best * 1e10) / 1e10


def train_and_calibrate(data_dir: Path, inject: bool = True) -> tuple[Mapper, FitReport]:
    entries = read_json(data_dir / "cpe_dictionary.json")
    aliases = read_json(data_dir / "vendor_aliases.json")
    dictionary = Dictionary.from_entries(entries)
    table = AliasTable(aliases)
    rows = load_rows(data_dir)
    split = {r.asset_id: r.label["split"] for r in rows}
    by_split = {
        name: [r for r in rows if split[r.asset_id] == name] for name in sorted(set(split.values()))
    }
    injected: list[Row] = []
    if inject:
        seen = {r.label["hardware_cpe"] for r in by_split["validation"] if r.in_dictionary}
        products = [p for p in dictionary.products if p.hardware_cpe in seen]
        injected = [Row(**g) for g in ambiguous_ghosts(dictionary, aliases, products)]
        by_split["validation"] = by_split["validation"] + injected
    probe = Mapper(dictionary, table, np.zeros(len(FEATURES)), 0.0, 1.0)
    xs: list[tuple[float, ...]] = []
    ys: list[float] = []
    for row in by_split["train"]:
        for cand in probe.candidates(parse_row(row.text, table)):
            xs.append(cand.features)
            ys.append(
                float(row.in_dictionary and cand.product.hardware_cpe == row.label["hardware_cpe"])
            )
    w, b = fit_logistic(np.array(xs), np.array(ys))
    mapper = Mapper(dictionary, table, w, b, 1.0)
    preds = {name: [mapper.predict(r.text) for r in rs] for name, rs in by_split.items()}

    open_mapper = Mapper(dictionary, table, w, b, 0.0)

    def outcome(name: str) -> tuple[list[float], list[bool]]:
        scores, ok = [], []
        for row, pred in zip(by_split[name], preds[name], strict=True):
            m = open_mapper.decide(pred)
            scores.append(pred.score if m.status == "mapped" else 0.0)
            ok.append(m.status == "mapped" and is_correct(row, m.hardware_cpe, m.firmware_cpe))
        return scores, ok

    val_scores, val_ok = outcome("validation")
    threshold = choose_threshold(val_scores, val_ok, TARGET_PRECISION)
    mapper.threshold = threshold
    val_rows, test_rows = by_split["validation"], by_split["test"]
    table_rows = [
        (t, evaluate(mapper, val_rows, preds["validation"], t))
        for t in (*TABLE_THRESHOLDS, threshold)
    ]
    table_rows.sort(key=lambda t: t[0])
    report = FitReport(
        threshold,
        table_rows,
        evaluate(mapper, val_rows, preds["validation"], threshold),
        evaluate(mapper, test_rows, preds["test"], threshold),
        baseline_metrics(mapper, test_rows),
        {n: float(v) for n, v in zip(FEATURES, w, strict=True)},
        float(b),
        {name: len(rs) for name, rs in by_split.items()},
        len(injected),
    )
    return mapper, report


def format_report(report: FitReport) -> str:
    def pct(x: float) -> str:
        return f"{x:.3f}"

    def prec(m: Metrics) -> str:
        return pct(m.precision) if m.mapped else "n/a"  # nothing mapped: precision is undefined

    lines = [
        "validation precision-coverage (rows: "
        f"{report.split_rows['validation']}, of which {report.injected} injected look-alikes, "
        f"target precision {TARGET_PRECISION})",
        "threshold  precision  coverage  mapped  wrong",
    ]
    for t, m in report.validation_table:
        mark = "  <- chosen" if t == report.threshold else ""
        lines.append(
            f"{t:9.4f}  {prec(m):>9}  {pct(m.coverage):>8}  {m.mapped:>6}  "
            f"{m.mapped - m.correct:>5}{mark}"
        )
    t, v = report.threshold, report.test
    lines += [
        "",
        f"chosen threshold: {t:.4f}",
        f"validation: precision {prec(report.validation)}, "
        f"coverage {pct(report.validation.coverage)}",
        f"test ({report.split_rows['test']} rows): precision {prec(v)}, "
        f"coverage {pct(v.coverage)}, not-in-dictionary rows mapped "
        f"{v.ghost_mapped}/{v.ghost_rows}",
        f"test baseline (best trigram cosine, never abstains): "
        f"precision {pct(report.baseline.precision)}",
    ]
    return "\n".join(lines)


def metrics_json(m: Metrics) -> dict:
    return {
        "rows": m.rows,
        "mapped": m.mapped,
        "correct": m.correct,
        "precision": round(m.precision, 6) if m.mapped else None,
        "coverage": round(m.coverage, 6),
        "ghost_mapped": m.ghost_mapped,
        "ghost_rows": m.ghost_rows,
    }


def fit_to_file(data_dir: Path, out: Path) -> FitReport:
    mapper, report = train_and_calibrate(data_dir)
    entries = read_json(data_dir / "cpe_dictionary.json")
    extra = {
        "target_precision": TARGET_PRECISION,
        "validation": metrics_json(report.validation),
        "test": metrics_json(report.test),
    }
    out.write_text(
        json.dumps(mapper.to_json(entries, extra), indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
