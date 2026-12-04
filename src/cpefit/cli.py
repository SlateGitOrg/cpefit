"""Command line interface: generate, parse, relate, fit, map, match."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Annotated

import typer

from .config import ConfigError
from .cpe import ANY, ATTRS, NA, CpeError, parse
from .fit import fit_to_file, format_report
from .generate import write_all
from .mapper import Mapper, Mapping
from .match import (
    format_matches,
    load_advisories,
    map_inventory,
    match_advisories,
    matches_json,
)
from .relate import attribute_table, name_relation

app = typer.Typer(
    add_completion=False,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
    no_args_is_help=True,
    help="Map OT asset inventory text to CPE 2.3 names and match advisories.",
)

MODEL_OPT = Annotated[Path, typer.Option("--model", help="Model file written by `fit`.")]


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(1)


def _show(value) -> str:
    return "ANY" if value is ANY else "NA" if value is NA else str(value)


@app.command()
def generate(
    seed: Annotated[int, typer.Option(help="Seed for the generator.")] = 9,
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("data"),
) -> None:
    """Write the fictional dictionary, inventory, labels, splits and advisories."""
    write_all(out, seed)
    typer.echo(f"wrote dictionary, inventory, labels, splits and advisories to {out}")


@app.command("parse")
def parse_command(cpe: Annotated[str, typer.Argument(help="CPE 2.3 formatted string.")]) -> None:
    """Validate a CPE 2.3 name and print its attributes."""
    try:
        wfn = parse(cpe)
    except CpeError as exc:
        raise _fail(str(exc)) from exc
    for attr in ATTRS:
        typer.echo(f"{attr:<11}{_show(wfn[attr])}")


@app.command()
def relate(
    source: Annotated[str, typer.Argument(help="Source CPE name (may hold wildcards).")],
    target: Annotated[str, typer.Argument(help="Target CPE name.")],
) -> None:
    """Print the NISTIR 7696 relation of the source name to the target name."""
    try:
        s, t = parse(source), parse(target)
    except CpeError as exc:
        raise _fail(str(exc)) from exc
    for attr, rel in attribute_table(s, t):
        typer.echo(f"{attr:<11}{rel.value}")
    typer.echo(f"name       {name_relation(s, t).value}")


@app.command()
def fit(
    data: Annotated[Path, typer.Option(help="Directory written by `generate`.")] = Path("data"),
    out: Annotated[Path, typer.Option(help="Where to write the model file.")] = Path("model.json"),
) -> None:
    """Fit the scorer on the training split and choose the abstain threshold on validation."""
    report = fit_to_file(data, out)
    typer.echo(format_report(report))
    typer.echo(f"\nmodel written to {out}")


def _review(mapping: Mapping) -> str:
    return " | ".join(f"{cpe} ({score:.4f})" for cpe, score in mapping.review)


def _csv(mapped: list[tuple[str, Mapping]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        ["asset_id", "status", "score", "firmware_cpe", "hardware_cpe", "hw_revision", "reason"]
        + ["review_candidates"]
    )
    for asset_id, m in mapped:
        review = _review(m) if m.status == "abstain" else ""
        w.writerow(
            [
                asset_id,
                m.status,
                f"{m.score:.4f}",
                m.firmware_cpe or "",
                m.hardware_cpe or "",
                m.hw_revision or "",
                m.reason or "",
                review,
            ]
        )
    return buf.getvalue()


@app.command("map")
def map_command(
    inventory: Annotated[Path, typer.Argument(help="CSV with asset_id and description.")],
    model: MODEL_OPT,
    out: Annotated[Path | None, typer.Option(help="Write CSV here instead of stdout.")] = None,
) -> None:
    """Map each inventory row to firmware and hardware CPEs, or abstain with 3 candidates."""
    mapped = map_inventory(Mapper.load(model), inventory)
    text = _csv(mapped)
    if out:
        out.write_text(text, encoding="utf-8")
    else:
        typer.echo(text, nl=False)


@app.command("match")
def match_command(
    inventory: Annotated[Path, typer.Argument(help="CSV with asset_id and description.")],
    model: MODEL_OPT,
    advisories: Annotated[Path, typer.Option(help="Directory of advisory JSON files.")],
    advisory: Annotated[str | None, typer.Option(help="Only this advisory id.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """List affected assets per advisory; abstained assets are listed as unmapped."""
    try:
        docs = load_advisories(advisories)
        if advisory:
            docs = [d for d in docs if d["id"] == advisory]
            if not docs:
                raise _fail(f"no advisory {advisory!r} in {advisories}")
        matches = match_advisories(docs, map_inventory(Mapper.load(model), inventory))
    except ConfigError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(matches_json(matches) if as_json else format_matches(matches))
