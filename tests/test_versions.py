from __future__ import annotations

import pytest

from cpefit.versions import canonical_version, compare_versions, parse_version


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("4.1.2", ((4, 1, 2), "")),
        ("V2.9.4", ((2, 9, 4), "")),
        ("FW 33.011", ((33, 11), "")),
        ("firmware 4.1", ((4, 1), "")),
        ("fw v 5.0b", ((5, 0), "b")),
        ("FW-V1.2", ((1, 2), "")),
    ],
)
def test_parse_strips_prefixes(text, expected):
    assert parse_version(text) == expected


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("4.1.2", "4.1.3", -1),
        ("4.1.10", "4.1.9", 1),
        ("4.1", "4.1.0", 0),
        ("33.011", "33.11", 0),
        ("V2.0", "2.0.0", 0),
        ("4.1a", "4.1", 1),
        ("4.1a", "4.1b", -1),
        ("4.1a", "4.1.2", -1),
        ("10.0", "9.9", 1),
    ],
)
def test_compare_versions(a, b, expected):
    assert compare_versions(a, b) == expected
    assert compare_versions(b, a) == -expected


def test_not_a_version_raises():
    with pytest.raises(ValueError, match="not a firmware version"):
        parse_version("n/a")


def test_canonical_version_drops_prefix_and_lowers_letters():
    assert canonical_version("FW V4.1.2B") == "4.1.2b"


@pytest.mark.parametrize(
    ("version", "entry", "expected"),
    [
        # hand-written expectations, so the ordering is not checked only against itself
        ("4.9", {"versionEndExcluding": "4.10"}, True),
        ("4.10", {"versionEndExcluding": "4.10"}, False),
        ("4.10", {"versionEndIncluding": "4.10"}, True),
        ("3.9", {"versionStartIncluding": "3.10"}, False),
        ("3.10", {"versionStartExcluding": "3.10"}, False),
        ("3.11", {"versionStartExcluding": "3.10"}, True),
        ("5.0", {"versionStartIncluding": "4.1", "versionEndExcluding": "5.0.1"}, True),
        ("5.0.1", {"versionStartIncluding": "4.1", "versionEndExcluding": "5.0.1"}, False),
        ("2.0b", {"versionEndExcluding": "2.0.1"}, True),
        ("2.0b", {"versionStartExcluding": "2.0"}, True),
        ("2.0", {"versionEndExcluding": "2.0b"}, True),
    ],
)
def test_range_checks_match_hand_written_expectations(version, entry, expected):
    from cpefit.config import version_in_bounds
    from cpefit.generate import _in_range

    assert version_in_bounds(version, entry) is expected
    assert _in_range(version, entry) is expected
