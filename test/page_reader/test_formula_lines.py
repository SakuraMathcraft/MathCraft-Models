"""Tests of :mod:`mathcraft_ocr.page_reader.formula_lines` (the Rust `join_tests`, plus checks of the
splitting on synthetic images)."""

import numpy as np
import pytest

from mathcraft_ocr.page_reader import formula_lines as fl


def test_compilable():
    assert fl.make_compilable(r"a = \left. \frac { 1 } { 2 } = \left. b \right| _ { 0 }") == r"a = \frac { 1 } { 2 } = \left. b \right| _ { 0 }"
    assert fl.make_compilable(r"\left( a \\ b \right)") == r"( a \\ b )"
    assert fl.make_compilable(r"\begin{cases} a & b & c \\ d & e \end{cases}") == r"\begin{cases} a & b \quad  c \\ d & e \end{cases}"
    assert fl.make_compilable(r"\begin{array} { r l } a & b & c \end{array}") == r"\begin{array} { r l } a & b \quad  c \end{array}"
    assert fl.make_compilable(r"x \hspace { 2 c m } y") == r"x \hspace {2cm} y"
    assert fl.make_compilable(r"\left( \begin{matrix} 0 & 1 \\ 1 & 0 \end{matrix} \right)") == r"\left( \begin{matrix} 0 & 1 \\ 1 & 0 \end{matrix} \right)"


def test_rows_keep_inner_matrices():
    row = r"\sigma _ { x } = \left( \begin{matrix} { 0 } & { 1 } \\ { 1 } & { 0 } \\ \end{matrix} \right),"
    t, _ = fl._merge_rows_visualtex([[("H = 1,", 1.0)], [(row, 1.0)]])
    assert r"\begin{matrix}" in t, t


def test_dark_frame_removed():
    img = np.zeros((60, 90, 3), dtype=np.uint8)
    img[6:-6, 6:-6] = 255
    img[25:35, 40:50] = 0
    mask = fl.ink_mask(img)
    assert mask.sum() == 100 and mask[25:35, 40:50].all()


def test_one_pixel_high_dark_image_raises():
    with pytest.raises(ValueError):
        fl.ink_mask(np.zeros((1, 50, 3), dtype=np.uint8))


def test_row_bands():
    assert fl.row_bands([False, True, True, False, True]) == [(1, 2), (4, 4)]
    assert fl.row_bands([]) == []
    assert fl.row_bands([True]) == [(0, 0)]


def test_alignment_and_compose():
    assert fl.align_latex_relation_lines(["x = 1", "+ 2", "y \\geq 3"]) == ("x &= 1", "&\\quad + 2", "y &\\geq 3")
    assert fl.compose_aligned_formula(["a=b", "c=d"]) == "\\begin{aligned}\na &= b \\\\\nc &= d\n\\end{aligned}"
    assert fl.compose_formula_line([r"\begin{aligned} x \end{aligned}", "{ y }"]) == "x y"
    assert fl._stack_rows(r"{\begin{aligned} a \\ b \end{aligned}}") == ["a", "b"]
    assert fl.make_compilable("x^a^b") == "{x^a}^b"


def test_wide_line_split():
    img = np.full((30, 600, 3), 255, dtype=np.uint8)
    img[8:22, 20:200] = 0
    img[8:22, 350:580] = 0
    groups = fl.split_formula_line_groups(img)
    assert len(groups) == 1
    assert [c.bbox for c in groups[0].crops] == [(14, 4, 206, 26), (344, 4, 586, 26)]


def test_ink_coverage():
    img = np.full((40, 100, 3), 255, dtype=np.uint8)
    img[10:20, 10:20] = 0
    img[10:20, 60:70] = 0
    cov = fl.formula_boxes_ink_coverage(img, [[[5.2, 5.0], [30.0, 5.0], [30.0, 25.7], [5.2, 25.7]]])
    assert cov == 0.5
    assert fl.formula_boxes_ink_coverage(img, []) == 0.0
