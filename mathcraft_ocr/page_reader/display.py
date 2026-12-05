"""Stage 3: one display formula, or a page? One display when the formula boxes hold the capture's ink
or none of its lines is prose. On a page, display lines become display boxes."""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np

from . import layout
from .blocks import Block
from .cjk import is_ideograph
from .formula_lines import formula_boxes_ink_coverage
from .models import FormulaBox

FORMULA_DOMINANT_MIN_INK_COVERAGE = 0.95
_MATH_CHARS = "=<>+^_/\\|∂∫∑∏√∞±×·≤≥≈≠→←∈∇′"


def _xyxy(f: FormulaBox) -> tuple[float, float, float, float]:
    return (f.box[0][0], f.box[0][1], f.box[2][0], f.box[2][1])


def _latin_words(text: str) -> int:
    return sum(1 for w in re.split(r"[^A-Za-z]", text) if len(w) >= 2)


def _gap(a, b) -> float:
    """Horizontal space between two xyxy rectangles (negative when they overlap)."""
    return max(a[0] - b[2], b[0] - a[2])


def group_display_lines(boxes: list[FormulaBox], texts: list[Block]) -> list[FormulaBox]:
    """Visual lines are blocks chained by vertical overlap; a line holding a formula box is a display
    line when it starts more than 1.5 em right of the margin (or is a display row with a note set off
    by an em) and its text is not dominant prose. Display lines closer than 1.2 em become one display
    box with at most one equation number; the formula boxes inside it go."""
    if not texts:
        return boxes
    items = [(_xyxy(f), None) for f in boxes] + [(layout.box_to_xyxy(t.bbox), t.text) for t in texts]
    heights = sorted(r[3] - r[1] for r, _ in items[len(boxes):])
    em = max(heights[len(heights) // 2], 4.0)
    margin = min(r[0] for r, _ in items)
    line = list(range(len(items)))

    def root(i: int) -> int:
        while line[i] != i:
            line[i] = line[line[i]]
            i = line[i]
        return i

    for a in range(len(items)):
        for b in range(a + 1, len(items)):
            ra, rb = items[a][0], items[b][0]
            if min(ra[3], rb[3]) - max(ra[1], rb[1]) >= 0.5 * min(ra[3] - ra[1], rb[3] - rb[1]):
                line[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for i in range(len(items)):
        groups.setdefault(root(i), []).append(i)
    displays = []
    for key in sorted(groups):
        text_items = [items[i] for i in groups[key] if items[i][1] is not None]
        formula_items = [items[i] for i in groups[key] if items[i][1] is None]
        if not formula_items:
            continue
        rects = [items[i][0] for i in groups[key]]
        x1, y1 = min(r[0] for r in rects), min(r[1] for r in rects)
        x2, y2 = max(r[2] for r in rects), max(r[3] for r in rects)
        text_w = formula_w = 0.0
        for i in groups[key]:
            if items[i][1] is None:
                formula_w += items[i][0][2] - items[i][0][0]
            else:
                text_w += items[i][0][2] - items[i][0][0]
        words = " ".join(t for _, t in text_items)
        note = all(_gap(r, f) >= em for r, _ in text_items for f, _ in formula_items)
        centred = x1 > margin + 1.5 * em
        if centred:
            prose = not note and text_w >= formula_w and is_prose_line(words)
        else:
            prose = line_is_prose(words, text_w, formula_w, note)
        if (centred or note) and not prose:
            displays.append(([y1, y2, x1, x2], any(layout.is_formula_label_text(t) for _, t in text_items)))
    if not displays:
        return boxes
    merged: list[list] = []
    for d, numbered in sorted(displays, key=lambda d: d[0][0]):
        if merged and d[0] - merged[-1][0][1] < 1.2 * em and not (merged[-1][1] and numbered):
            m = merged[-1][0]
            m[1], m[2], m[3] = max(m[1], d[1]), min(m[2], d[2]), max(m[3], d[3])
            merged[-1][1] = merged[-1][1] or numbered
        else:
            merged.append([list(d), numbered])

    def inside(f: FormulaBox, m: list[float]) -> bool:
        r = _xyxy(f)
        return m[2] <= (r[0] + r[2]) / 2.0 <= m[3] and m[0] <= (r[1] + r[3]) / 2.0 <= m[1]

    out = [f for f in boxes if not any(inside(f, m) for m, _ in merged)]
    for m, _ in merged:
        template = next((f for f in boxes if inside(f, m)), None)
        if template is not None:
            out.append(replace(template, box=layout.xyxy_to_box(m[2], m[0], m[3], m[1]), label="isolated"))
    return out


def has_prose_line(texts: list[Block], formulas: list[FormulaBox]) -> bool:
    """Whether a line of the capture is prose: the text blocks on it take at least half of the line's
    width and read as prose. A word or a note inside a display's line, or a piece of a formula the
    boxes missed, is no prose line."""
    rects = [layout.box_to_xyxy(t.bbox) for t in texts]
    for _, ty1, _, ty2 in rects:
        band = max(ty2 - ty1, 1.0)
        line = [i for i, r in enumerate(rects) if max(min(r[3], ty2) - max(r[1], ty1), 0.0) >= 0.5 * min(band, r[3] - r[1])]
        line_formulas = [r for r in map(_xyxy, formulas) if max(min(r[3], ty2) - max(r[1], ty1), 0.0) >= 0.5 * band]
        text_w = formula_w = 0.0
        for i in line:
            text_w += rects[i][2] - rects[i][0]
        for r in line_formulas:
            formula_w += r[2] - r[0]
        note = bool(line_formulas) and all(_gap(rects[i], r) >= band for i in line for r in line_formulas)
        if line_is_prose(" ".join(texts[i].text for i in line), text_w, formula_w, note):
            return True
    return False


def line_is_prose(words: str, text_w: float, formula_w: float, note: bool) -> bool:
    """Prose and no note set off by a wide space, holding real prose (6 Chinese characters or 3 words)
    or taking as much width as the formulas."""
    if note or not is_prose_line(words):
        return False
    return sum(map(is_ideograph, words)) >= 6 or _latin_words(words) >= 3 or text_w >= formula_w


def is_prose_line(text: str) -> bool:
    """Chinese, or at least two words of two or more letters, and no mathematical symbol."""
    if any(c in _MATH_CHARS or "Ͱ" <= c <= "Ͽ" for c in text):
        return False
    return any(map(is_ideograph, text)) or _latin_words(text) >= 2


def is_formula_dominant_image(rgb: np.ndarray, boxes: list[FormulaBox]) -> bool:
    if not boxes or any(b.label != "isolated" for b in boxes):
        return False
    return formula_boxes_ink_coverage(rgb, [list(b.box) for b in boxes]) >= FORMULA_DOMINANT_MIN_INK_COVERAGE
