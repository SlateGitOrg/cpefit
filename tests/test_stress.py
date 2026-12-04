from __future__ import annotations

import json

import pytest

from cpefit.fit import Row, evaluate, load_rows
from cpefit.mapper import Mapper
from cpefit.normalise import osa_distance
from cpefit.stress import GHOSTS_PER_MODEL, ambiguous_ghosts


def _ghosts(mapper, data_dir, split):
    aliases = json.loads((data_dir / "vendor_aliases.json").read_text())
    seen = {r.label["hardware_cpe"] for r in load_rows(data_dir) if r.label["split"] == split}
    products = [p for p in mapper.dictionary.products if p.hardware_cpe in seen]
    return products, [Row(**g) for g in ambiguous_ghosts(mapper.dictionary, aliases, products)]


def test_injected_rows_are_unlisted_models_one_digit_from_a_listed_one(mapper, data_dir):
    products, rows = _ghosts(mapper, data_dir, "validation")
    keys = {p.key for p in mapper.dictionary.products}
    assert len(rows) >= len(products)
    for row in rows:
        assert not row.in_dictionary
        model = row.label["model"].lower().replace("-", "")
        assert model not in keys
        near = [k for k in keys if len(k) == len(model) and osa_distance(k, model) == 1]
        assert near, row.text


def test_injected_rows_are_deterministic(mapper, data_dir):
    products, a = _ghosts(mapper, data_dir, "validation")
    _, b = _ghosts(mapper, data_dir, "validation")
    assert [(r.asset_id, r.text) for r in a] == [(r.asset_id, r.text) for r in b]
    assert len(a) <= GHOSTS_PER_MODEL * len(products)


def test_injected_rows_reach_the_threshold_instead_of_the_hard_rule(mapper, data_dir):
    """The rows the generator makes are all rejected by a rule; these are decided by the score."""
    _, rows = _ghosts(mapper, data_dir, "validation")
    assert rows and all(mapper.predict(r.text).reason is None for r in rows)


def test_threshold_abstains_on_most_held_out_look_alikes(mapper, data_dir):
    """Look-alikes of test-split products were never used to fit the threshold."""
    _, rows = _ghosts(mapper, data_dir, "test")
    preds = [mapper.predict(r.text) for r in rows]
    decisions = [mapper.decide(p) for p in preds]
    open_door = Mapper(mapper.dictionary, mapper.aliases, mapper.weights, mapper.bias, 0.0)
    assert all(open_door.decide(p).status == "mapped" for p in preds)  # the model alone is fooled
    mapped = sum(d.status == "mapped" for d in decisions)
    below = sum(d.reason == "below_threshold" for d in decisions)
    assert mapped / len(rows) <= 0.2
    assert below / len(rows) >= 0.7


def test_decide_flips_at_the_threshold(mapper, data_dir):
    _, rows = _ghosts(mapper, data_dir, "validation")
    pred = max((mapper.predict(r.text) for r in rows), key=lambda p: p.score)
    for offset, status, reason in ((1e-9, "abstain", "below_threshold"), (-1e-9, "mapped", None)):
        probe = Mapper(
            mapper.dictionary, mapper.aliases, mapper.weights, mapper.bias, pred.score + offset
        )
        decision = probe.decide(pred)
        assert (decision.status, decision.reason) == (status, reason)
    below = Mapper(
        mapper.dictionary, mapper.aliases, mapper.weights, mapper.bias, pred.score + 1e-9
    )
    assert len(below.decide(pred).review) == 3


def test_a_rule_rejection_is_not_reported_as_below_threshold(mapper):
    decision = mapper.map_text("QUILLMARK AUTO ZZ-9999 FW 1.0")
    assert decision.reason == "no_model_match"


@pytest.mark.parametrize(
    "scores, ok, expected",
    [
        ([0.99, 0.98, 0.9, 0.85, 0.8], [True, True, True, False, False], 0.9),
        ([0.99, 0.9, 0.8, 0.7], [True, False, True, True], 0.99),
    ],
)
def test_choose_threshold_moves_above_the_errors(scores, ok, expected):
    from cpefit.fit import choose_threshold

    assert choose_threshold(scores, ok, 0.97) == expected


def test_held_out_precision_needs_the_threshold(mapper, data_dir):
    """Test rows plus look-alikes of test products: open door misses 0.95, the fit meets it."""
    products, ghosts = _ghosts(mapper, data_dir, "test")
    rows = [r for r in load_rows(data_dir) if r.label["split"] == "test"] + ghosts
    preds = [mapper.predict(r.text) for r in rows]
    open_door = evaluate(mapper, rows, preds, 0.0)
    fitted = evaluate(mapper, rows, preds, mapper.threshold)
    assert open_door.precision < 0.95
    assert fitted.precision >= 0.95
    assert fitted.mapped < open_door.mapped
    assert fitted.coverage >= 0.75
