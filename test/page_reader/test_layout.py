"""Layout helpers: box geometry, text rules, masks, conflicts."""

import numpy as np

from mathcraft_ocr.page_reader.layout import (
    Block,
    InformativeParams,
    formula_mask_margin,
    is_formula_anchor_text,
    is_formula_label_text,
    is_informative_box,
    is_page_number_text,
    mask_boxes,
    resolve_formula_text_conflicts,
    split_text_box_around_formulas,
    xyxy_to_box,
)


def test_text_rules():
    assert is_formula_label_text(" (12) ") and is_formula_label_text("3.1a") and not is_formula_label_text("(12)\n)")
    assert is_formula_anchor_text("Where:") and is_formula_anchor_text("THEN") and not is_formula_anchor_text("where is")
    assert is_page_number_text("xiv") and is_page_number_text("XIV") and is_page_number_text("12")
    # no Python IGNORECASE extras (dotless i) and no match before a final newline
    assert not is_page_number_text("ı") and not is_page_number_text("12\n")


def test_masks_and_boxes():
    assert formula_mask_margin(640, 100) == 2
    assert formula_mask_margin(1600, 100) == 2  # 2.5 rounds to even
    assert formula_mask_margin(2240, 100) == 4  # 3.5 rounds to even
    img = np.zeros((20, 30, 3), np.uint8)
    out = mask_boxes(img, [xyxy_to_box(5.7, 5.2, 10.9, 8.0)], 2)
    assert out[3:10, 3:12].min() == 255 and out[:3].max() == 0 and out[:, 12:].max() == 0
    assert not is_informative_box(img, xyxy_to_box(0, 0, 5, 20), InformativeParams.TEXT)
    assert is_informative_box(img, xyxy_to_box(0, 0, 10, 10), InformativeParams.TEXT)
    white = np.full((20, 30, 3), 255, np.uint8)
    assert not is_informative_box(white, xyxy_to_box(0, 0, 10, 10), InformativeParams.TEXT)
    pieces = split_text_box_around_formulas(xyxy_to_box(0, 0, 100, 10), [xyxy_to_box(40, 0, 50, 10)])
    assert pieces == [xyxy_to_box(0, 0, 40, 10), xyxy_to_box(50, 0, 100, 10)]


def test_conflicts():
    f = Block("isolated", xyxy_to_box(100, 100, 500, 140), "a=b", 0.9, "formula_rec")
    label = Block("text", xyxy_to_box(600, 105, 640, 135), "(3)", 0.9, "text_rec")
    covered = Block("text", xyxy_to_box(200, 105, 260, 135), "ab", 0.9, "text_rec")
    out = resolve_formula_text_conflicts([label, covered, f], (1000, 600))
    assert [b.text for b in out] == ["(3)", "a=b"]
    assert out[0].role == "formula_label" and label.role == ""
