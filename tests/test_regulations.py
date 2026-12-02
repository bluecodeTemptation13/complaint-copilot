"""Parser tests on MADE-UP text shaped like eCFR XML. Not real regulation."""
import pytest

from src.core.regulations import leading_markers, lookup_product, parse_section
from src.core.search import search


def xml(*paragraphs, tail=""):
    body = "".join(f"<P>{p}</P>" for p in paragraphs)
    return f"<DIV8><HEAD>sample</HEAD>{body}{tail}</DIV8>"


def ids(chunks):
    return [c["paragraph_id"] for c in chunks]


def test_one_paragraph_can_open_two_levels():
    chunks = parse_section(xml("(a) <I>Fruit</I>—(1) <I>Apples.</I> Apples are red."),
                           "1005.11", "2026-01-01")
    assert ids(chunks) == ["1005.11(a)", "1005.11(a)(1)"]
    assert "Fruit" in chunks[1]["search_text"]


def test_heading_ending_in_full_stop_opens_two_levels():
    # the format that broke the first real build
    chunks = parse_section(xml("(a) <I>Fruit timing; general.</I> (1) Pick apples.",
                               "(2) Wash apples."), "1026.13", "d")
    assert ids(chunks) == ["1026.13(a)", "1026.13(a)(1)", "1026.13(a)(2)"]
    assert chunks[0]["text"] == "Fruit timing; general."
    assert chunks[1]["text"] == "Pick apples."


def test_reference_after_a_heading_is_not_split():
    chunks = parse_section(xml("(a) <I>Fruit.</I> Rule (1) of this sample applies."),
                           "1026.13", "d")
    assert ids(chunks) == ["1026.13(a)"]


def test_cross_reference_is_not_split():
    chunks = parse_section(xml("(a) See paragraphs (b)(1) and (c) of this sample."),
                           "1005.11", "d")
    assert ids(chunks) == ["1005.11(a)"]


def test_all_four_levels():
    chunks = parse_section(xml("(a) A.", "(1) One.", "(i) Roman.", "(A) Upper.",
                               "(ii) Roman two.", "(2) Two.", "(b) B."), "1005.11", "d")
    assert ids(chunks)[3] == "1005.11(a)(1)(i)(A)"
    assert ids(chunks)[-1] == "1005.11(b)"


def test_letter_i_after_h():
    letters = [f"({c}) Text." for c in "abcdefg"]
    chunks = parse_section(xml(*letters, "(h) H.", "(1) One.", "(i) Letter i."),
                           "1026.13", "d")
    assert ids(chunks)[-1] == "1026.13(i)"


def test_roman_i_under_h():
    letters = [f"({c}) Text." for c in "abcdefg"]
    chunks = parse_section(xml(*letters, "(h) H.", "(1) One.", "(i) Roman.",
                               "(ii) Roman."), "1026.13", "d")
    assert ids(chunks)[-2] == "1026.13(h)(1)(i)"


def test_unnumbered_text_joins_previous_paragraph():
    chunks = parse_section(xml("(a) Start.", tail="<FP>Continued.</FP>"), "1005.11", "d")
    assert chunks[0]["text"] == "Start. Continued."


def test_duplicate_id_fails_loudly():
    with pytest.raises(ValueError):
        parse_section(xml("(a) A.", "(a) Again."), "1005.11", "d")


def test_marker_without_text():
    assert leading_markers("(a) Plain words.") == ([("a", "")], "Plain words.")


def test_product_lookup():
    assert lookup_product("Credit card")["regulation"] == "Reg Z"
    assert lookup_product("Money transfer, virtual currency, or money service")["regulation"] == "Reg E"
    assert lookup_product("Mortgage") is None


def test_search_respects_regulation_filter():
    base = {"paragraph_id": "x", "search_text": "bank investigates the error"}
    chunks = [{**base, "regulation": "Reg E"}, {**base, "regulation": "Reg Z"}]
    assert [r["regulation"] for r in search(chunks, "investigation", "Reg Z")] == ["Reg Z"]
    assert search(chunks, "zebra") == []
