from __future__ import annotations

import pytest

from cpefit.config import ConfigError, evaluate_advisory, evaluate_node
from cpefit.cpe import parse

FW = "cpe:2.3:o:quillmark:qx-2000_firmware:{}:*:*:*:*:*:*:*"
HW2000 = "cpe:2.3:h:quillmark:qx-2000:-:*:*:*:*:*:*:*"
HW200 = "cpe:2.3:h:quillmark:qx-200:-:*:*:*:*:*:*:*"
FW_RANGE = "cpe:2.3:o:quillmark:qx-2000_firmware:*:*:*:*:*:*:*:*"


def asset(version: str, hw: str) -> list:
    return [parse(FW.format(version)), parse(hw)]


def bounded(**bounds) -> dict:
    entry = {"criteria": FW_RANGE, "vulnerable": True, **bounds}
    return {"operator": "OR", "cpeMatch": [entry]}


def fw_on_hw(hw: str, negate: bool = False) -> dict:
    return {
        "operator": "AND",
        "children": [
            bounded(versionEndExcluding="4.1.3"),
            {
                "operator": "OR",
                "negate": negate,
                "cpeMatch": [{"criteria": hw, "vulnerable": False}],
            },
        ],
    }


def test_firmware_on_matching_hardware_is_affected():
    result = evaluate_node(fw_on_hw(HW2000), asset("4.1.2", HW2000))
    assert result.matched
    assert [h.criteria for h in result.hits] == [FW_RANGE]


def test_same_firmware_on_the_sibling_model_is_not_affected():
    assert not evaluate_node(fw_on_hw(HW2000), asset("4.1.2", HW200)).matched


def test_advisory_wraps_nodes_and_reports_the_matching_path():
    adv = {"id": "X", "configurations": [fw_on_hw(HW2000)]}
    res = evaluate_advisory(adv, asset("4.1.2", HW2000))
    assert res.affected
    assert res.hits[0].path == "configurations[0].children[0].cpeMatch[0]"
    assert "<4.1.3" in res.hits[0].describe()
    assert not evaluate_advisory(adv, asset("4.1.2", HW200)).affected


@pytest.mark.parametrize(
    ("bounds", "version", "expected"),
    [
        ({"versionEndExcluding": "4.1.3"}, "4.1.2", True),
        ({"versionEndExcluding": "4.1.3"}, "4.1.3", False),
        ({"versionEndIncluding": "4.1.3"}, "4.1.3", True),
        ({"versionEndIncluding": "4.1.3"}, "4.1.4", False),
        ({"versionStartIncluding": "4.0"}, "4.0", True),
        ({"versionStartIncluding": "4.0"}, "3.9.9", False),
        ({"versionStartExcluding": "4.0"}, "4.0", False),
        ({"versionStartExcluding": "4.0"}, "4.0.1", True),
        ({"versionStartIncluding": "4.0", "versionEndExcluding": "4.2"}, "4.1.9", True),
        ({"versionStartIncluding": "4.0", "versionEndExcluding": "4.2"}, "4.2", False),
        ({"versionEndExcluding": "10.0"}, "9.9", True),
        ({"versionEndExcluding": "33.011"}, "33.010", True),
    ],
)
def test_version_bound_types(bounds, version, expected):
    assert evaluate_node(bounded(**bounds), asset(version, HW2000)).matched is expected


def test_exact_version_criteria_matches_only_that_version():
    node = {"cpeMatch": [{"criteria": FW.format("4.1.2"), "vulnerable": True}]}
    assert evaluate_node(node, asset("4.1.2", HW2000)).matched
    assert not evaluate_node(node, asset("4.1.3", HW2000)).matched


def test_negate_flips_its_child():
    child = bounded(versionEndExcluding="4.1.3")
    plain = {"operator": "AND", "children": [child]}
    flipped = {"operator": "AND", "negate": True, "children": [child]}
    assert evaluate_node(plain, asset("4.1.2", HW2000)).matched
    assert not evaluate_node(flipped, asset("4.1.2", HW2000)).matched
    assert evaluate_node(flipped, asset("4.1.3", HW2000)).matched


def test_negated_hardware_branch_means_every_model_but_one():
    node = fw_on_hw(HW2000, negate=True)
    assert evaluate_node(node, asset("4.1.2", HW200)).matched
    assert not evaluate_node(node, asset("4.1.2", HW2000)).matched


def test_non_vulnerable_match_alone_never_makes_an_asset_affected():
    adv = {"configurations": [{"cpeMatch": [{"criteria": HW2000, "vulnerable": False}]}]}
    assert not evaluate_advisory(adv, asset("4.1.2", HW2000)).affected


def test_or_node_matches_when_any_entry_matches():
    node = {"operator": "OR", "cpeMatch": [{"criteria": HW200}, {"criteria": HW2000}]}
    assert evaluate_node(node, asset("1.0", HW2000)).matched


def test_bounds_on_a_criteria_that_already_pins_a_version_are_rejected():
    node = {"cpeMatch": [{"criteria": FW.format("4.1.2"), "versionEndExcluding": "9"}]}
    with pytest.raises(ConfigError, match="version"):
        evaluate_node(node, asset("4.1.2", HW2000))


def test_unknown_operator_is_rejected():
    with pytest.raises(ConfigError, match="operator"):
        evaluate_node({"operator": "XOR", "cpeMatch": []}, [])


def test_unparseable_asset_version_is_an_error_not_unaffected():
    node = bounded(versionEndExcluding="4.1.3")
    with pytest.raises(ConfigError, match="not comparable"):
        evaluate_node(node, asset("4.1.2-rc1", HW2000))


def test_empty_negated_node_does_not_match():
    assert not evaluate_node({"negate": True}, asset("4.1.2", HW2000)).matched
    assert not evaluate_node({"operator": "AND", "negate": True}, asset("4.1.2", HW2000)).matched
