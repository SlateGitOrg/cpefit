from __future__ import annotations

import json

import pytest
from conftest import clean
from typer.testing import CliRunner

from cpefit.cli import app
from cpefit.generate import write_all
from cpefit.match import (
    load_advisories,
    map_inventory,
    match_advisories,
    matches_json,
)

runner = CliRunner()


@pytest.fixture(scope="module")
def mapped(mapper, data_dir):
    return map_inventory(mapper, data_dir / "inventory.csv")


def test_affected_mapped_assets_equal_truth_for_every_advisory(mapped, data_dir):
    truth = json.loads((data_dir / "advisory_truth.json").read_text())
    advisories = load_advisories(data_dir / "advisories")
    assert len(advisories) == 20
    matches = match_advisories(advisories, mapped)
    abstained = {a for a, m in mapped if m.status != "mapped"}
    for match in matches:
        got = {a for a, _ in match.affected}
        assert got == set(truth[match.advisory_id]) - abstained, match.advisory_id
        assert not got & abstained


def test_abstained_assets_appear_only_as_unmapped(mapped, data_dir):
    advisories = load_advisories(data_dir / "advisories")
    abstained = tuple(sorted(a for a, m in mapped if m.status != "mapped"))
    for match in match_advisories(advisories, mapped):
        assert match.unmapped == abstained
        assert not {a for a, _ in match.affected} & set(abstained)


def test_inventory_is_mapped_in_asset_id_order(mapped):
    ids = [a for a, _ in mapped]
    assert ids == sorted(ids) and len(ids) == 900


def test_advisories_cover_every_bound_type_and_node_feature(data_dir):
    text = "".join(p.read_text() for p in (data_dir / "advisories").glob("*.json"))
    for key in (
        "versionStartIncluding",
        "versionStartExcluding",
        "versionEndIncluding",
        "versionEndExcluding",
    ):
        assert key in text
    docs = load_advisories(data_dir / "advisories")
    ands = [d for d in docs if d["configurations"][0].get("operator") == "AND"]
    assert len(ands) >= 4
    assert '"negate": true' in text


def test_matches_json_lists_paths(mapped, data_dir):
    docs = load_advisories(data_dir / "advisories")
    data = json.loads(matches_json(match_advisories(docs, mapped)))
    first = next(d for d in data if d["affected"])
    assert first["affected"][0]["paths"][0].startswith("configurations[0]")


def test_cli_parse_prints_attributes():
    result = runner.invoke(
        app, ["parse", "cpe:2.3:o:quillmark:qx-2000_firmware:4.1.2:*:*:*:*:*:*:*"]
    )
    out = clean(result.output)
    assert result.exit_code == 0
    assert "vendor quillmark" in out and "version 4.1.2" in out and "update ANY" in out


def test_cli_parse_rejects_a_short_name():
    result = runner.invoke(app, ["parse", "cpe:2.3:o:quillmark:qx:1" + ":*" * 6])
    assert result.exit_code == 1
    assert "expected 13 components, found 12" in clean(result.output)


def test_cli_relate_reports_superset():
    result = runner.invoke(
        app,
        [
            "relate",
            "cpe:2.3:o:quillmark:*:*:*:*:*:*:*:*:*",
            "cpe:2.3:o:quillmark:qx-2000_firmware:4.1.2:*:*:*:*:*:*:*",
        ],
    )
    assert result.exit_code == 0
    assert clean(result.output).endswith("name SUPERSET")


def test_cli_generate_is_reproducible_and_matches_committed_data(tmp_path, data_dir):
    result = runner.invoke(app, ["generate", "--seed", "9", "--out", str(tmp_path)])
    assert result.exit_code == 0
    expected = sorted(p.relative_to(data_dir) for p in data_dir.rglob("*") if p.is_file())
    generated = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file())
    assert generated == expected
    assert len(expected) == 26  # 6 top-level files and 20 advisories
    for rel in expected:
        assert (tmp_path / rel).read_bytes() == (data_dir / rel).read_bytes(), rel
    assert (tmp_path / "advisories" / "DEMO-ICSA-26-020.json").exists()


def test_generator_seed_changes_the_data(tmp_path, data_dir):
    write_all(tmp_path, seed=10)
    assert (tmp_path / "inventory.csv").read_bytes() != (data_dir / "inventory.csv").read_bytes()


def test_cli_fit_map_match_end_to_end_and_deterministic(tmp_path, data_dir):
    outputs = []
    for run in ("a", "b"):
        model = tmp_path / f"{run}.json"
        fit = runner.invoke(app, ["fit", "--data", str(data_dir), "--out", str(model)])
        assert fit.exit_code == 0
        assert "chosen threshold" in clean(fit.output)
        mapped = runner.invoke(app, ["map", str(data_dir / "inventory.csv"), "--model", str(model)])
        assert mapped.exit_code == 0
        outputs.append((model.read_bytes(), mapped.output))
    assert outputs[0] == outputs[1]
    lines = outputs[0][1].splitlines()
    assert lines[0].startswith("asset_id,status,score,firmware_cpe")
    assert [r.split(",")[0] for r in lines[1:]] == sorted(r.split(",")[0] for r in lines[1:])
    assert any(",abstain," in r for r in lines) and any(",mapped," in r for r in lines)


def test_cli_match_lists_unmapped_and_filters_by_advisory(tmp_path, data_dir):
    model = tmp_path / "m.json"
    runner.invoke(app, ["fit", "--data", str(data_dir), "--out", str(model)])
    args = [
        "match",
        str(data_dir / "inventory.csv"),
        "--model",
        str(model),
        "--advisories",
        str(data_dir / "advisories"),
        "--advisory",
        "DEMO-ICSA-26-012",
    ]
    result = runner.invoke(app, args)
    out = clean(result.output)
    assert result.exit_code == 0
    assert out.startswith("DEMO-ICSA-26-012") and "unmapped, not evaluated" in out
    missing = runner.invoke(app, [*args[:-1], "NOPE"])
    assert missing.exit_code == 1 and "no advisory" in clean(missing.output)
