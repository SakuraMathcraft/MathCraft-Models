"""Tests ported from the reference's ``equation_numbers.rs``."""

from mathcraft_ocr.geometry import xyxy_to_box as box_from_xyxy
from mathcraft_ocr.page_reader.blocks import Block
from mathcraft_ocr.page_reader.equation_numbers import (
    bind_equation_numbers,
    read_equation_number,
    split_equation_number,
    with_equation_number,
)


def test_numbers():
    assert read_equation_number("( 1 . 3 1 )", False) == "1.31"
    assert read_equation_number("（３.６０a）", True) == "3.60a"
    assert read_equation_number("1.31", True) is None
    assert read_equation_number("(x+1)", False) is None
    assert split_equation_number("a=b \\tag{2.4}") == ("a=b", "2.4")
    assert split_equation_number("a=b \\eqno(2.4)")[1] == "2.4"
    assert with_equation_number("a=b \\tag{9}", "2.4") == "a=b\n\\tag{2.4}"


def test_final_newline():
    # ``$`` is the end of the text (no match before a final newline)
    assert read_equation_number("12\n", False) == "12"
    assert split_equation_number("a \\tag{3}\n")[1] == "3"


def test_bind_equation_numbers():
    formulas = [Block("isolated", box_from_xyxy(100.0, 10.0, 400.0, 50.0), "a=b", 0.9, "formula_rec")]
    texts = [
        Block("text", box_from_xyxy(500.0, 20.0, 540.0, 40.0), "(1.2)", 0.9, "text_rec"),
        Block("text", box_from_xyxy(10.0, 80.0, 300.0, 100.0), "prose", 0.9, "text_rec"),
    ]
    prose = bind_equation_numbers(formulas, texts)
    assert [b.text for b in prose] == ["prose"]
    assert formulas[0].text == "a=b\n\\tag{1.2}"
