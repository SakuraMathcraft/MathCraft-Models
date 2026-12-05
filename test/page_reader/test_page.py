"""Tests ported from the reference's ``page.rs``."""

import sys
import types

try:
    import mathcraft_ocr.page_reader.cjk  # noqa: F401
except ImportError:  # until cjk.py exists: the one name page.py uses, as cjk.rs defines it
    _stub = types.ModuleType("mathcraft_ocr.page_reader.cjk")
    _stub.is_ideograph = lambda c: "㐀" <= c <= "䶿" or "一" <= c <= "鿿"
    sys.modules["mathcraft_ocr.page_reader.cjk"] = _stub

from mathcraft_ocr.page_reader import layout  # noqa: E402
from mathcraft_ocr.page_reader.blocks import Block  # noqa: E402
from mathcraft_ocr.page_reader.page import (  # noqa: E402
    Display,
    Inline,
    Text,
    _match_brackets,
    _starts_new_item,
    group_end,
    markdown,
    paragraphs,
    peel_text,
)


def block(kind, x1, y1, x2, y2, text):
    source = "text_rec" if kind == "text" else "formula_rec"
    b = Block(kind, layout.xyxy_to_box(x1, y1, x2, y2), text, 0.99, source)
    b.image_size = (1000, 600)
    return b


def test_text_leaves_formulas():
    assert peel_text(r"\text{价} x") == ("价", "x", None)
    assert peel_text(r"\text{例3 解方程} \quad x ^ { 2 } - 5 x = 0") == ("例3 解方程", "x ^ { 2 } - 5 x = 0", None)
    assert peel_text(r"x = 1 \text{，}") == (None, "x = 1", "，")
    assert peel_text(r"\text{only 5\% text}") == ("only 5% text", "", None)
    assert peel_text(r"\text{a} \text{b} x") == ("a b", "x", None)
    # kept: text between math, text with a script, inside groups and environments
    assert peel_text(r"\text{面积} S = \pi r ^ { 2 }") == ("面积", r"S = \pi r ^ { 2 }", None)
    for kept in [
        r"a \text{ and } b",
        r"\text{a} ^ { 2 }",
        r"x ^ \text{a}",
        r"{ \text{a} } x",
        r"\begin{aligned} \text{a} &= b \end{aligned}",
        r"x = y",
    ]:
        assert peel_text(kept) == (None, kept, None), kept


def test_display_formulas_stand_on_their_own_lines():
    blocks = [
        block("text", 10.0, 10.0, 200.0, 40.0, "The energy is"),
        block("embedding", 210.0, 10.0, 300.0, 40.0, "E = h \\nu"),
        block("text", 305.0, 10.0, 400.0, 40.0, ". where"),
        block("isolated", 300.0, 100.0, 700.0, 160.0, "\\text{例3 解方程} x ^ { 2 } = 0"),
        block("text", 10.0, 200.0, 100.0, 230.0, "总"),
        block("embedding", 110.0, 200.0, 200.0, 230.0, "\\text{价} x ="),
        block("text", 210.0, 200.0, 300.0, 230.0, "单价"),
    ]
    blocks = layout.annotate_blocks(blocks, (1000, 600))
    assert (
        markdown(paragraphs(blocks), True)
        == "The energy is $E = h \\nu$. where\n\n$$\n\\text{例3 解方程} x ^ { 2 } = 0\n$$\n\n总价$x =$单价"
    )


def test_wrapped_lines_join_into_paragraphs():
    # a paragraph wrapped over two lines, an indented paragraph, a list item, a short last line
    blocks = [
        block("text", 10.0, 10.0, 600.0, 40.0, "The energy of a photon is propor-"),
        block("text", 10.0, 50.0, 590.0, 80.0, "tional to its frequency and the paper"),
        block("text", 10.0, 90.0, 300.0, 120.0, "ends here."),
        block("text", 60.0, 130.0, 600.0, 160.0, "A new paragraph starts with an indent and"),
        block("text", 10.0, 170.0, 600.0, 200.0, "goes on until this line reaches the right edge,"),
        block("text", 60.0, 210.0, 600.0, 240.0, "and an indented line after it is a new paragraph."),
        block("text", 10.0, 250.0, 600.0, 280.0, "(1) first item that is long enough to wrap and"),
        block("text", 50.0, 290.0, 400.0, 320.0, "goes on under its own text."),
        block("text", 10.0, 330.0, 400.0, 360.0, "(2) second item"),
    ]
    blocks = layout.annotate_blocks(blocks, (1000, 600))
    assert markdown(paragraphs(blocks), True) == (
        "The energy of a photon is proportional to its frequency and the paper ends here.\n"
        "A new paragraph starts with an indent and goes on until this line reaches the right edge,\n"
        "and an indented line after it is a new paragraph.\n"
        "(1) first item that is long enough to wrap and goes on under its own text.\n"
        "(2) second item"
    )
    assert (
        _starts_new_item("（2）x")
        and _starts_new_item("1. x")
        and _starts_new_item("① 若")
        and _starts_new_item("一、x")
        and _starts_new_item("(b) x")
        and not _starts_new_item("10 个")
    )


def test_a_bracket_pair_read_in_two_widths_becomes_one():
    p = [Text("在长于"), Inline("\\tau_c"), Text("（但可能短于"), Inline("\\tau_U"), Text(")的时间")]
    _match_brackets(p)
    assert p[2] == Text("（但可能短于")
    assert p[4] == Text("）的时间")
    p = [Text("由式（3.29)可知")]
    _match_brackets(p)
    assert p[0] == Text("由式(3.29)可知")
    # pairs already of one width stay
    p = [Text("（甲）和 (b)")]
    _match_brackets(p)
    assert p[0] == Text("（甲）和 (b)")


def test_display_numbers_and_group_end():
    assert markdown([[Display("a=b", "1.2")]], True) == "$$\na=b\n\\tag{1.2}\n$$"
    assert markdown([[Display("a=b", "1.2")]], False) == "$$\na=b\n$$"
    assert group_end("{a\\}b}c", 0) == 6
    assert group_end("{a", 0) is None
