from __future__ import annotations

import string

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cpefit.cpe import (
    ANY,
    ATTRS,
    NA,
    CpeError,
    bind,
    has_wildcard,
    make,
    parse,
    split_components,
    unquote,
    wildcard_regex,
)

FW = "cpe:2.3:o:quillmark:qx-2000_firmware:4.1.2:*:*:*:*:*:*:*"


def test_round_trip_is_byte_for_byte():
    wfn = parse(FW)
    assert wfn["part"] == "o"
    assert wfn["vendor"] == "quillmark"
    assert wfn["product"] == "qx-2000_firmware"
    assert wfn["version"] == "4.1.2"
    assert wfn["update"] is ANY
    assert bind(wfn) == FW


def test_na_and_any_bind_to_hyphen_and_star():
    wfn = parse("cpe:2.3:h:quillmark:qx-2000:-:*:*:*:*:*:*:*")
    assert wfn["version"] is NA
    assert wfn["update"] is ANY
    assert bind(wfn) == "cpe:2.3:h:quillmark:qx-2000:-:*:*:*:*:*:*:*"


def test_quoted_colon_parses_and_round_trips():
    s = r"cpe:2.3:a:acme\:corp:widget:1.0:*:*:*:*:*:*:*"
    wfn = parse(s)
    assert wfn["vendor"] == r"acme\:corp"
    assert unquote(str(wfn["vendor"])) == "acme:corp"
    assert bind(wfn) == s


def test_split_keeps_escaped_colons_together():
    assert split_components(r"a\:b:c") == [r"a\:b", "c"]


def test_quoting_of_dot_and_hyphen_is_canonicalised():
    wfn = parse(r"cpe:2.3:a:ven\-dor:widget:1\.0:*:*:*:*:*:*:*")
    assert wfn["vendor"] == "ven-dor"
    assert wfn["version"] == "1.0"


def test_literal_hyphen_value_is_distinct_from_na():
    wfn = parse(r"cpe:2.3:a:acme:widget:\-:*:*:*:*:*:*:*")
    assert wfn["version"] == "\\-"
    assert bind(wfn).split(":")[5] == "\\-"


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("cpe:2.3:o:quillmark:qx-2000_firmware:4.1.2:*:*:*:*:*:*", "expected 13 components"),
        ("cpe:2.3:o:quillmark:qx-2000_firmware:4.1.2:*:*:*:*:*:*:*:*", "expected 13 components"),
        ("cpe:2.3:o:quil*mark:qx:1:*:*:*:*:*:*:*", "only allowed at the start or end"),
        ("cpe:2.3:o:quill?mark:qx:1:*:*:*:*:*:*:*", "only allowed at the start or end"),
        ("cpe:2.3:x:quillmark:qx:1:*:*:*:*:*:*:*", "part: must be one of"),
        ("cpe:2.3:-:quillmark:qx:1:*:*:*:*:*:*:*", "part: a bare"),
        ("cpe:2.2:o:quillmark:qx:1:*:*:*:*:*:*:*", "must start with"),
        ("cpe:2.3:o:quill!mark:qx:1:*:*:*:*:*:*:*", "must be backslash-quoted"),
        ("cpe:2.3:o::qx:1:*:*:*:*:*:*:*", "empty component"),
        ("cpe:2.3:o:quillmark:qx:1:*:*:*:*:*:*:a\\", "dangling backslash"),
        ("cpe:2.3:o:quillmark:qx:1:**:*:*:*:*:*:*", "wildcard"),
    ],
)
def test_invalid_names_are_rejected_with_a_reason(bad, message):
    with pytest.raises(CpeError, match=message):
        parse(bad)


def test_leading_and_trailing_wildcards_are_accepted():
    wfn = parse("cpe:2.3:o:quill*:*qx:??1:*:*:*:*:*:*:*")
    assert wfn["vendor"] == "quill*"
    assert wfn["product"] == "*qx"
    assert wfn["version"] == "??1"
    assert has_wildcard("quill*") and not has_wildcard(r"quill\*")


def test_bind_refuses_bare_hyphen_and_bad_part():
    with pytest.raises(CpeError):
        bind(make("o", "acme", "-"))
    with pytest.raises(CpeError):
        bind(make("x", "acme", "widget"))


def test_wildcard_regex_matches_whole_value_case_insensitively():
    assert wildcard_regex("QX-*").fullmatch("qx-2000")
    assert wildcard_regex("q?").fullmatch("qx")
    assert not wildcard_regex("q?").fullmatch("qxx")
    assert wildcard_regex(r"a\*b").fullmatch("a*b")


QUOTED = [c for c in string.punctuation if c not in "._-"]
body_token = st.one_of(
    st.sampled_from(list(string.ascii_letters + string.digits + "_.-")),
    st.sampled_from(QUOTED).map(lambda c: "\\" + c),
)
affix = st.sampled_from(["", "*", "?", "??"])
strings = st.builds(
    lambda lead, body, trail: lead + body + trail,
    affix,
    st.lists(body_token, min_size=1, max_size=8).map("".join),
    affix,
).filter(lambda v: v != "-")
values = st.one_of(st.just(ANY), st.just(NA), strings)
wfns = st.fixed_dictionaries(
    {a: values for a in ATTRS if a != "part"} | {"part": st.sampled_from(["a", "o", "h", ANY])}
)


@given(wfns)
def test_generated_wfns_round_trip_through_bind_and_parse(wfn):
    fs = bind(wfn)
    assert parse(fs) == wfn
    assert bind(parse(fs)) == fs
