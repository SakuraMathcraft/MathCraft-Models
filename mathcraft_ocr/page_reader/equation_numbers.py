"""Equation numbers printed beside a display formula (upstream 0.3.5 ``equation_numbers.py``).

A number is a small bracketed group on the right, across a blank lane from the formula and level
with it. It is cut off the image and read on its own; the reading must be a number such as ``1.31``,
``3.60a`` or ``2-4``. The formula is then read without it and the number is written as ``\\tag{..}``.
"""

from __future__ import annotations

import re
from itertools import pairwise

import numpy as np

from .blocks import Block, box_xyxy
from .ink import ink_mask, row_bands

_NUMBER_RE = re.compile(r"[0-9]{1,4}(?:[.-][0-9]{1,4}){0,3}[a-zA-Z]?")
_EXPLICIT_RE = re.compile(r"\\(?:tag\s*\*?\s*\{\s*([^{}]+?)\s*\}|eqno\s*(\([^()]+\)))\s*\Z")
# NFKC for the characters a number can hold: full-width ASCII and the ideographic space
_NFKC = {o: o - 0xFEE0 for o in range(0xFF01, 0xFF5F)} | {0x3000: " "}


def read_equation_number(text: str, parenthesized: bool) -> str | None:
    """The number in ``text`` (``(1.31)`` or, unless ``parenthesized``, ``1.31``)."""
    value = "".join(text.translate(_NFKC).split())
    if value.startswith("(") and value.endswith(")"):
        value = value[1:-1]
    elif parenthesized:
        return None
    return value if _NUMBER_RE.fullmatch(value) else None


def split_equation_number(text: str) -> tuple[str, str | None]:
    """A reading that ends in ``\\tag{..}`` or ``\\eqno(..)`` split into the formula and its number."""
    m = _EXPLICIT_RE.search(text)
    if m is not None:
        v = read_equation_number(m[1] or m[2], False)
        if v is not None:
            return text[: m.start()].rstrip(), v
    return text, None


def with_equation_number(text: str, number: str) -> str:
    """The formula with its number as ``\\tag{..}`` on a line of its own."""
    return f"{split_equation_number(text)[0].rstrip()}\n\\tag{{{number}}}"


def separate_equation_number(rgb: np.ndarray) -> tuple[int, np.ndarray] | None:
    """(the formula's width, the number's crop) when a number sits on the right of a dark-on-light
    image; the formula is the image's left part."""
    height, width = rgb.shape[:2]
    if height < 12 or width < 64:
        return None
    mask = ink_mask(rgb)
    columns = row_bands(mask.any(axis=0).tolist())
    last_right = columns[-1][1] if columns else 0
    for (_, last_body), (left, _) in reversed(list(pairwise(columns))):
        if left < width * 0.62:
            break
        gap = left - last_body - 1
        if gap < 10:
            continue
        group = mask[:, left : last_right + 1]
        rows = np.flatnonzero(group.any(axis=1))
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        size, span = bottom - top, group.shape[1]
        if not (max(8.0, width * 0.008) <= size and 1.0 <= span / size <= 5.2):
            continue
        if gap < size * 1.55 or not _has_brackets(group[top:bottom]):
            continue
        body_rows = np.flatnonzero(mask[:, :left].any(axis=1))
        if body_rows[0] <= (top + bottom) / 2.0 <= body_rows[-1]:
            label = rgb[max(0, top - 3) : bottom + 3, left - 3 : last_right + 4].copy()
            return last_body + 1 + min(6, gap // 2), label
    return None


def _has_brackets(label: np.ndarray) -> bool:
    """Both ends of the group curve like round brackets."""
    height = label.shape[0]
    end = max(3, height // 3)
    for edge in (label[:, :end], label[:, ::-1][:, :end]):
        # the first ink column per row, from the outer edge inwards
        x = edge[edge.any(axis=1)].argmax(axis=1)
        band = max(1, len(x) // 5)
        if len(x) < height * 0.7 or min(np.median(x[:band]), np.median(x[-band:])) - x.min() < 1.0:
            return False
    return True


def bind_equation_numbers(formulas: list[Block], texts: list[Block]) -> list[Block]:
    """A text block that is only a bracketed number, right of a display formula and level with it
    (nothing else between them), becomes that display's ``\\tag{..}`` (``formulas`` is changed in
    place). Returns the text blocks that stay text."""
    displays = [
        (i, box_xyxy(b.bbox))
        for i, b in enumerate(formulas)
        if b.kind == "isolated" or b.kind == "display_formula" or b.is_display is True
    ]
    if not displays or not texts:
        return texts
    text_boxes = [box_xyxy(b.bbox) for b in texts]
    formula_boxes = [box_xyxy(b.bbox) for b in formulas]
    assigned: set[int] = set()
    prose: list[Block] = []
    for tag_index, (block, (left, top, _, bottom)) in enumerate(zip(texts, text_boxes)):
        number = read_equation_number(block.text, True)
        height = bottom - top
        center = (top + bottom) / 2.0
        candidates = [
            (index, right, abs(center - (y1 + y2) / 2.0))
            for index, (_, y1, right, y2) in displays
            if number is not None
            and left - right >= max(2.0, height * 0.2)
            and y1 - height * 0.15 <= center <= y2 + height * 0.15
            and not any(
                other != tag_index and min(x2, left) - max(x1, right) > height * 0.15 and ty1 <= center <= ty2
                for other, (x1, ty1, x2, ty2) in enumerate(text_boxes)
            )
            and not any(
                other != index and right <= x1 < left and fy1 <= center <= fy2
                for other, (x1, fy1, _, fy2) in enumerate(formula_boxes)
            )
        ]
        # the nearest centre, then the rightmost formula edge
        index = min(candidates, key=lambda c: (c[2], -c[1]))[0] if candidates else None
        existing = split_equation_number(formulas[index].text)[1] if index is not None else None
        if index is None or index in assigned or (existing is not None and existing != number):
            prose.append(block)
            continue
        formulas[index].text = with_equation_number(formulas[index].text, number)
        assigned.add(index)
    return prose
