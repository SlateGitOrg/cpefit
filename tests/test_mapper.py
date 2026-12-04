from __future__ import annotations

import json

import numpy as np

from cpefit.fit import (
    TARGET_PRECISION,
    choose_threshold,
    is_correct,
    load_rows,
    train_and_calibrate,
)
from cpefit.mapper import FEATURES, Mapper, fit_logistic


def test_test_split_precision_and_coverage_at_the_fitted_threshold(report):
    assert report.test.precision >= 0.95
    assert report.test.coverage >= 0.75


def test_threshold_trades_coverage_for_precision(report):
    """Without the threshold the validation split misses the target; with it the split meets it."""
    table = dict(report.validation_table)
    open_door = table[0.5]
    assert open_door.precision < TARGET_PRECISION - 0.05
    assert report.validation.precision >= TARGET_PRECISION
    assert report.validation.mapped < open_door.mapped  # rows were withheld to get there
    assert report.threshold > 0.5
    stricter = table[0.99]
    assert stricter.precision >= TARGET_PRECISION
    assert stricter.coverage < report.validation.coverage  # more threshold, less coverage
    mapped = [m.mapped for _t, m in report.validation_table]
    assert mapped == sorted(mapped, reverse=True)  # raising the threshold never maps more


def test_fitted_threshold_is_not_just_the_lowest_positive_score(data_dir, report):
    plain, plain_report = train_and_calibrate(data_dir, inject=False)
    assert plain_report.injected == 0 and report.injected > 0
    assert report.threshold > plain.threshold + 0.1


def test_few_rows_for_unlisted_products_are_mapped(report):
    assert report.test.ghost_rows >= 10
    assert report.test.ghost_mapped / report.test.ghost_rows <= 0.02


def test_baseline_without_abstention_is_clearly_worse(report):
    assert report.baseline.precision <= report.test.precision - 0.05


def test_splits_share_no_product_line(data_dir):
    lines: dict[str, set[str]] = {}
    for row in load_rows(data_dir):
        lines.setdefault(row.label["split"], set()).add(row.label["line"])
    assert not lines["train"] & lines["validation"]
    assert not lines["train"] & lines["test"]
    assert not lines["validation"] & lines["test"]


def test_sibling_models_are_never_swapped(mapper, data_dir):
    checked = 0
    for row in load_rows(data_dir):
        if row.label["split"] != "test" or not row.in_dictionary:
            continue
        m = mapper.map_text(row.text)
        if m.status == "mapped":
            checked += 1
            assert m.hardware_cpe == row.label["hardware_cpe"], row.text
    assert checked > 100


def test_qx_200_and_qx_2000_stay_apart_in_every_split(mapper, data_dir):
    seen = {"qx-200": 0, "qx-2000": 0}
    for row in load_rows(data_dir):
        model = row.label["model"].lower()
        if row.label["vendor"] != "quillmark" or model not in seen:
            continue
        m = mapper.map_text(row.text)
        if m.status == "mapped":
            seen[model] += 1
            assert m.hardware_cpe.split(":")[4] == model, row.text
    assert all(seen.values())


def test_hand_written_rows_map_to_firmware_and_hardware(mapper):
    m = mapper.map_text("QUILLMARK AUTO QX-2000 CPU FW 4.1.2")
    assert m.status == "mapped"
    assert m.hardware_cpe == "cpe:2.3:h:quillmark:qx-2000:-:*:*:*:*:*:*:*"
    assert m.firmware_cpe == "cpe:2.3:o:quillmark:qx-2000_firmware:4.1.2:*:*:*:*:*:*:*"
    other = mapper.map_text("QUILLMARK AUTO QX 200 Module V4.1.2")
    assert other.hardware_cpe == "cpe:2.3:h:quillmark:qx-200:-:*:*:*:*:*:*:*"
    assert other.firmware_cpe == "cpe:2.3:o:quillmark:qx-2000_firmware:4.1.2:*:*:*:*:*:*:*"


def test_unknown_vendor_and_unknown_model_abstain_with_review_candidates(mapper):
    unknown_vendor = mapper.map_text("ACME WIDGETS ZZ-9999 FW 1.0")
    assert unknown_vendor.status == "abstain" and unknown_vendor.reason == "no_vendor"
    unknown_model = mapper.map_text("QUILLMARK AUTO ZZ-9999 FW 1.0")
    assert unknown_model.status == "abstain"
    assert 1 <= len(unknown_model.review) <= 3


def test_firmware_product_without_a_version_abstains(mapper):
    m = mapper.map_text("QUILLMARK AUTO QX-2000 CPU")
    assert m.status == "abstain" and m.reason == "no_version"


def test_abstained_rows_carry_three_ranked_candidates(mapper, data_dir):
    for row in load_rows(data_dir):
        if row.in_dictionary:
            continue
        m = mapper.map_text(row.text)
        if m.status == "abstain" and m.reason != "no_vendor":
            assert len(m.review) == 3
            scores = [s for _c, s in m.review]
            assert scores == sorted(scores, reverse=True)
            return
    raise AssertionError("no abstained row with a vendor found")


def test_candidates_are_limited_to_the_resolved_vendor_and_top_ten(mapper):
    from cpefit.normalise import parse_row

    cands = mapper.candidates(parse_row("QUILLMARK AUTO QX-2000 FW 4.1.2", mapper.aliases))
    assert 0 < len(cands) <= 10
    assert {c.product.vendor for c in cands} == {"quillmark"}
    assert len(cands[0].features) == len(FEATURES)


def test_choose_threshold_is_the_lowest_score_reaching_the_target():
    scores = [0.99, 0.95, 0.9, 0.8, 0.7, 0.6]
    ok = [True, True, True, True, False, False]
    assert choose_threshold(scores, ok, 0.97) == 0.8
    assert choose_threshold(scores, ok, 0.6) == 0.6


def test_choose_threshold_keeps_decimal_scores_exact():
    # 0.57 * 1e10 is 5699999999.999999 in floating point; a bare floor would give 0.5699999999
    assert choose_threshold([0.57], [True], 0.97) == 0.57


def test_choose_threshold_maps_nothing_when_the_target_is_out_of_reach():
    t = choose_threshold([0.9, 0.8], [False, False], 0.97)
    assert t > 1.0


def test_logistic_regression_separates_a_simple_problem():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 2))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(float)
    w, b = fit_logistic(x, y)
    acc = (((x @ w + b) > 0) == (y > 0)).mean()
    assert acc > 0.95 and w[0] > w[1] > 0


def test_l2_penalty_shrinks_weights():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(100, 2))
    y = (x[:, 0] > 0).astype(float)
    loose, _ = fit_logistic(x, y, l2=1e-6)
    tight, _ = fit_logistic(x, y, l2=0.5)
    assert np.linalg.norm(tight) < np.linalg.norm(loose)


def test_is_correct_requires_both_names(data_dir):
    row = next(r for r in load_rows(data_dir) if r.in_dictionary and r.label["firmware_cpe"])
    assert is_correct(row, row.label["hardware_cpe"], row.label["firmware_cpe"])
    assert not is_correct(row, row.label["hardware_cpe"], None)
    assert not is_correct(row, "cpe:2.3:h:other:x:-:*:*:*:*:*:*:*", row.label["firmware_cpe"])


def test_model_file_round_trips_with_the_same_decisions(mapper, tmp_path, data_dir):
    entries = json.loads((data_dir / "cpe_dictionary.json").read_text())
    path = tmp_path / "model.json"
    path.write_text(json.dumps(mapper.to_json(entries)))
    loaded = Mapper.load(path)
    for row in load_rows(data_dir)[:120]:
        assert loaded.map_text(row.text) == mapper.map_text(row.text)


def test_fit_is_deterministic(data_dir, mapper, report):
    again, report2 = train_and_calibrate(data_dir)
    assert again.weights.tolist() == mapper.weights.tolist()
    assert again.bias == mapper.bias
    assert report2.threshold == report.threshold
