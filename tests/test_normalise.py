from __future__ import annotations

import pytest

from cpefit.normalise import (
    AliasTable,
    extract_model_key,
    extract_version,
    model_key,
    osa_distance,
    parse_row,
    tokens,
)

ALIASES = {
    "quillmark": ["Quillmark Automation", "QUILLMARK AUTO", "Quillmark Auto Inc"],
    "veridane": ["Veridane Controls", "VERIDANE CTRL"],
}


@pytest.mark.parametrize(
    ("text", "version", "revision"),
    [
        ("QX-2000 FW 33.011", "33.011", None),
        ("QX-2000 V2.9.4", "2.9.4", None),
        ("QX-2000 firmware 4.1", "4.1", None),
        ("QX-2000 fw: 4.1.2", "4.1.2", None),
        ("QX-2000 Rev. B", None, "B"),
        ("QX-2000 Rev B FW 1.2", "1.2", "B"),
        ("QX-2000 CPU", None, None),
        ("QX-2000 3.1.4", "3.1.4", None),
    ],
)
def test_version_extraction_table(text, version, revision):
    info = extract_version(text)
    assert (info.version, info.hw_revision) == (version, revision)


def test_version_text_is_removed_from_the_remainder():
    assert "33" not in extract_version("QX-2000 FW 33.011").remainder


def test_tokens_expand_abbreviations_and_drop_legal_suffixes():
    assert tokens("VERIDANE CTRL GmbH") == ["veridane", "controls"]
    assert tokens("Quillmark Auto Inc.") == ["quillmark", "automation"]


@pytest.mark.parametrize("text", ["QX-2000", "qx 2000", "QX2000", "Qx_2000"])
def test_model_key_is_hyphen_and_space_insensitive(text):
    assert model_key(text) == "qx2000"


def test_model_extraction_joins_letter_and_digit_tokens():
    assert extract_model_key(["cpu", "qx", "2000"]) == "qx2000"
    assert extract_model_key(["qx2000", "module"]) == "qx2000"
    assert extract_model_key(["controller", "module"]) is None


def test_vendor_resolves_through_alias_and_abbreviation():
    table = AliasTable(ALIASES)
    for text in ("QUILLMARK AUTO QX-2000 CPU FW 4.1.2", "Quillmark Automation QX 2000 V4.1.2"):
        row = parse_row(text, table)
        assert row.vendor.key == "quillmark" and row.vendor.match == 1.0
        assert (row.model_key, row.version) == ("qx2000", "4.1.2")


def test_vendor_with_one_typo_matches_with_lower_confidence():
    row = parse_row("QUILMARK AUTO QX-2000 FW 4.1.2", AliasTable(ALIASES))
    assert row.vendor.key == "quillmark" and row.vendor.match == 0.5


def test_unknown_vendor_resolves_to_none():
    assert parse_row("ACME QX-2000 FW 1.0", AliasTable(ALIASES)).vendor is None


def test_osa_distance_counts_edits_and_adjacent_swaps():
    assert osa_distance("qx200", "qx2000") == 1
    assert osa_distance("qx2000", "qx2000") == 0
    assert osa_distance("qx2000", "qx2005") == 1
    assert osa_distance("qx2000", "xq2000") == 1
    assert osa_distance("abc", "") == 3
