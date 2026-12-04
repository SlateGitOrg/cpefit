from __future__ import annotations

import pytest

from cpefit.cpe import ANY, NA, parse
from cpefit.relate import Relation, attribute_relation, name_relation

E, SUB, SUP, D, U = (
    Relation.EQUAL,
    Relation.SUBSET,
    Relation.SUPERSET,
    Relation.DISJOINT,
    Relation.UNDEFINED,
)


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        (ANY, ANY, E),
        (ANY, NA, SUP),
        (ANY, "qx", SUP),
        (NA, ANY, SUB),
        (NA, NA, E),
        (NA, "qx", D),
        ("qx", ANY, SUB),
        ("qx", NA, D),
        ("qx", "qx", E),
        ("QX", "qx", E),
        ("qx", "qy", D),
        ("qx*", "qx-2000", SUP),
        ("*2000", "qx-2000", SUP),
        ("q?-2000", "qx-2000", SUP),
        ("qy*", "qx-2000", D),
        ("q?", "qxx", D),
        (r"a\*", r"a\*", E),
        (r"a\*", "a*", U),
        (ANY, "qx*", U),
        (NA, "qx*", U),
        ("qx", "qx*", U),
        ("qx*", "qx*", U),
    ],
)
def test_attribute_relation_table(source, target, expected):
    assert attribute_relation(source, target) is expected


def n(fs: str):
    return parse(fs)


FW = n("cpe:2.3:o:quillmark:qx-2000_firmware:4.1.2:*:*:*:*:*:*:*")


def test_vendor_wide_name_is_superset_of_a_specific_name():
    assert name_relation(n("cpe:2.3:o:quillmark:*:*:*:*:*:*:*:*:*"), FW) is SUP


def test_identical_names_are_equal_and_reverse_of_superset_is_subset():
    assert name_relation(FW, FW) is E
    assert name_relation(FW, n("cpe:2.3:o:quillmark:*:*:*:*:*:*:*:*:*")) is SUB


def test_vendor_mismatch_is_disjoint():
    assert name_relation(n("cpe:2.3:o:veridane:*:*:*:*:*:*:*:*:*"), FW) is D


def test_target_with_wildcard_is_undefined():
    target = n("cpe:2.3:o:quillmark:qx-2000_firmware:4.1.*:*:*:*:*:*:*:*")
    assert name_relation(FW, target) is U


def test_mixed_superset_and_subset_is_undefined():
    source = n("cpe:2.3:o:quillmark:*:4.1.2:*:*:*:*:*:*:*")
    target = n("cpe:2.3:o:quillmark:qx-2000_firmware:*:*:*:*:*:*:*:*")
    assert name_relation(source, target) is U


def test_a_single_disjoint_attribute_wins_over_everything_else():
    source = n("cpe:2.3:o:quillmark:*:9.9:*:*:*:*:*:*:*")
    assert name_relation(source, FW) is D


def test_hardware_part_is_disjoint_from_firmware_part():
    hw = n("cpe:2.3:h:quillmark:qx-2000:-:*:*:*:*:*:*:*")
    assert name_relation(hw, FW) is D
