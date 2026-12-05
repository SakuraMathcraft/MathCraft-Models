"""Layout: text OCR around formulas (masks, splits, the informative-box test), conflicts between
formula and text blocks, line grouping, two-column detection, line roles and reading order.

Blocks keep upstream's string fields (``kind``, ``role``, ``source``). Sorting is stable and compares
``(page, column, y1, x1)`` tuples; ties keep input order (text blocks come before formula blocks).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import pairwise
from string import ascii_letters

import numpy as np

from ..geometry import (
    box_to_points,
    box_to_xyxy,
    is_informative_ocr_box,
    overlap_ratio,
    union_box,
    xyxy_to_box,
    y_overlap_ratio,
)
from ..geometry import mask_boxes as _mask_boxes
from ..geometry import split_text_box_around_formulas as _split_text_box
from ._num import median_f64
from .blocks import Block, Box4, Size

__all__ = [  # the box helpers are used through this module by reader.py and display.py
    "Block", "InformativeParams", "annotate_blocks", "box_to_points", "box_to_xyxy", "formula_mask_margin",
    "is_formula_label_text", "is_informative_box", "mask_boxes", "merged_text_lines",
    "resolve_formula_text_conflicts", "split_text_box_around_formulas", "xyxy_to_box",
]  # fmt: skip


def _union_box(blocks: list[Block]) -> Box4:
    return union_box([b.bbox for b in blocks])


def _cx(b: Block) -> float:
    x1, _, x2, _ = box_to_xyxy(b.bbox)
    return (x1 + x2) / 2.0


def formula_mask_margin(width: int, height: int) -> int:
    """``max(2, round(max(W, H) / 640))`` (round half to even): how far formulas are masked out."""
    return max(round(max(width, height) / 640.0), 2)


def mask_boxes(image: np.ndarray, boxes: list[Box4], margin: int) -> np.ndarray:
    """A copy of the image with each box, grown by ``margin``, painted white."""
    return _mask_boxes(image, boxes, margin=margin)


@dataclass(frozen=True)
class InformativeParams:
    """Thresholds of :func:`is_informative_box`."""

    min_width: float
    min_height: float
    min_area: float
    blank_mean_threshold: float
    blank_std_threshold: float


# The defaults, used for text boxes and segments.
InformativeParams.TEXT = InformativeParams(6.0, 6.0, 48.0, 249.0, 4.0)
# The values ``recognize_mixed`` uses for detected formula boxes.
InformativeParams.FORMULA = InformativeParams(4.0, 4.0, 24.0, 252.0, 3.0)


def is_informative_box(image: np.ndarray, b: Box4, p: InformativeParams) -> bool:
    """Big enough and not a blank (bright and flat) crop."""
    return is_informative_ocr_box(image, b, **vars(p))


def split_text_box_around_formulas(text_box: Box4, formula_boxes: list[Box4]) -> list[Box4]:
    """The parts of a text line left and right of every formula that overlaps it."""
    return [s.box for s in _split_text_box(text_box, formula_boxes)]


_PAGE_NUMBER_RE = re.compile(r"(?:\d{1,4}|[ivxlcdmIVXLCDM]{1,8})\Z")
# (no letter of these words has a non-ASCII case variant, so IGNORECASE is exact)
_FORMULA_ANCHOR_RE = re.compile(r"(?:where|then|therefore|hence)\s*[:,.]?\Z", re.IGNORECASE)
_FORMULA_LABEL_RE = re.compile(r"\(?\d{1,4}(?:\.\d{1,4})?[a-z]?\)?\Z")
_DISPLAY_MATH_TEXT_RE = re.compile(
    r"\\begin\s*\{\s*(?:aligned|align|array|matrix|pmatrix|bmatrix|vmatrix|cases|split|gathered)\s*\}"
    r"|\\left\s*\(|\\begin\s*\{\s*matrix\s*\}"
)
_CHOICE_RE = re.compile(r"[(（]?[A-HＡ-Ｈ]\s*[.．、)）]")
_PAREN_LABEL_RE = re.compile(r"[\(（]\s*\d{1,4}(?:[.\-]\d{1,4})*[a-z]?\s*[\)）]\Z")
_BRACKETS_RE = re.compile(r"(?:\[\]|\(\)|\|\||\|)\Z")


def is_formula_label_text(text: str) -> bool:
    """An equation number: ``(12)``, ``3.1a``, ..."""
    return _FORMULA_LABEL_RE.match(text.strip()) is not None


def is_formula_anchor_text(text: str) -> bool:
    """A word that leads into a formula: ``where``, ``then:``, ..."""
    return _FORMULA_ANCHOR_RE.match(text.strip()) is not None


def is_page_number_text(text: str) -> bool:
    """A page number (the callers strip first)."""
    return _PAGE_NUMBER_RE.match(text) is not None


def has_display_math_text(text: str) -> bool:
    """Aligned-type environments or ``\\left(``."""
    return _DISPLAY_MATH_TEXT_RE.search(text) is not None


def _is_inline_formula_like(b: Block) -> bool:
    return b.kind in ("embedding", "formula", "inline_formula")


def _is_display_formula_like(b: Block) -> bool:
    return b.kind in ("isolated", "display_formula") or (
        b.source == "formula_rec" and b.kind not in ("embedding", "inline_formula")
    )


def _is_conflict_formula(b: Block) -> bool:
    return b.kind in ("formula", "embedding", "inline_formula", "isolated", "display_formula") or b.source == "formula_rec"


def _crosses_page_midline(x1: float, x2: float, page_width: float) -> bool:
    return x1 <= page_width * 0.45 and x2 >= page_width * 0.55


def _width_of(size: Size | None) -> int | None:
    return size[0] if size is not None and size[0] > 0 else None


def _column(x1: float, x2: float, page_width: float, center: float) -> int:
    midline = page_width * 0.5
    if x1 >= midline or x2 <= midline:
        return int(x1 >= midline)
    if x2 - x1 >= page_width * 0.7 or _crosses_page_midline(x1, x2, page_width):
        return 0
    return int(center >= midline)


def block_column(b: Block) -> int:
    """0 = left (or full width), 1 = right."""
    w = _width_of(b.image_size)
    if w is None:
        return 0
    x1, _, x2, _ = box_to_xyxy(b.bbox)
    return _column(x1, x2, float(w), (x1 + x2) / 2.0)


def _line_column(line: list[Block], line_box: Box4, two_column_layout: bool) -> int:
    if not line or not two_column_layout:
        return 0
    w = _width_of(line[0].image_size)
    if w is None:
        return block_column(line[0])
    x1, _, x2, _ = box_to_xyxy(line_box)
    return _column(x1, x2, float(w), median_f64([_cx(b) for b in line]))


def _two_column_refs(blocks: list[Block], image_size: Size | None) -> bool:
    # labels and anchors sit at the right margin without making a column
    kept = [b for b in blocks if b.role not in ("formula_label", "formula_anchor")]
    decided = _column_evidence(kept, image_size)
    return decided if decided is not None else _two_column_base(kept, image_size)


def _page_width(blocks: list[Block], image_size: Size | None) -> float:
    size = image_size if image_size is not None or not blocks else blocks[0].image_size
    return float(size[0]) if size is not None else 0.0


def _column_evidence(blocks: list[Block], image_size: Size | None) -> bool | None:
    """Lines grouped as one column; a line whose blocks meet at the page middle next to an
    inline formula (within 2 % of the width) reads across, a line with a blank gap of at least 2.5 %
    of the width at the middle breaks at a gutter. More readings across than gutter breaks: one
    column; two or more gutter breaks and no reading across: two columns; otherwise undecided. Lines
    with two or more answer-choice labels (``A.``, ``（B）``) are not counted."""
    page_width = _page_width(blocks, image_size)
    if page_width <= 0.0 or not blocks:
        return None
    content = [b for b in blocks if b.text.strip() and b.kind in ("text", "embedding", "inline_formula")]
    across = breaks = 0
    for line in _group_refs(content, image_size, False, False):
        if len(line) < 2 or sum(b.kind == "text" and bool(_CHOICE_RE.match(b.text.strip())) for b in line) >= 2:
            continue
        spans = sorted(((r[0], r[2], b.kind != "text") for b in line for r in [box_to_xyxy(b.bbox)]), key=lambda s: s[:2])
        if any(_crosses_page_midline(x1, x2, page_width) for x1, x2, _ in spans):
            continue  # upstream's own continuation test sees blocks across the middle
        gaps = [
            (p1[0] - p0[1], p0[2] or p1[2])
            for p0, p1 in pairwise(spans)
            if p0[1] <= page_width * 0.55 and p1[0] >= page_width * 0.45
        ]
        if gaps:
            gap, by_formula = max(gaps)
            if gap <= page_width * 0.02 and by_formula:
                across += 1
            elif gap >= page_width * 0.025:
                breaks += 1
    if across >= max(breaks, 1):
        return False
    return True if breaks >= 2 and across == 0 else None


def _two_column_base(blocks: list[Block], image_size: Size | None) -> bool:
    """Upstream ``_is_two_column_layout``."""
    page_width = _page_width(blocks, image_size)
    if not blocks or page_width <= 0.0:
        return False
    candidates = [b for b in blocks if b.kind == "text" and b.text.strip()]
    if len(candidates) < 3:
        centers = [
            _cx(b)
            for b in blocks
            for x1, _, x2, _ in [box_to_xyxy(b.bbox)]
            if _is_display_formula_like(b) and x2 - x1 < page_width * 0.62 and not _crosses_page_midline(x1, x2, page_width)
        ]
        return any(c < page_width * 0.46 for c in centers) and any(c > page_width * 0.54 for c in centers)
    if _has_repeated_midline_continuations(blocks, page_width):
        return False
    wide = left = 0
    right_candidates = []
    for b in candidates:
        x1, _, x2, _ = box_to_xyxy(b.bbox)
        if x2 - x1 >= page_width * 0.62 or _crosses_page_midline(x1, x2, page_width):
            wide += 1
        elif (x1 + x2) / 2.0 < page_width * 0.46:
            left += 1
        elif (x1 + x2) / 2.0 > page_width * 0.54:
            right_candidates.append(b)
    right = len(right_candidates)
    if right >= 3 and sum(is_page_number_text(b.text.strip()) for b in right_candidates) / right >= 0.65:
        return False
    if wide >= max(2, int(len(candidates) * 0.22)):
        return False
    if len(candidates) >= 6:
        return left >= 3 and right >= 3
    center_display = any(
        _is_display_formula_like(b) and _crosses_page_midline(*box_to_xyxy(b.bbox)[::2], page_width) for b in blocks
    )
    return wide == 0 and left >= 2 and (right >= 2 or (right >= 1 and center_display))


def _has_repeated_midline_continuations(blocks: list[Block], page_width: float) -> bool:
    """Two or more single-column-grouped lines that run across the middle of the page mean the page
    is one column."""
    content = [b for b in blocks if b.text.strip()]
    page_height = max(
        (float(b.image_size[1]) for b in content if b.image_size is not None and b.image_size[1] > 0), default=0.0
    )
    count = 0
    for line in _group_refs(content, None, False, False):
        boxes = [box_to_xyxy(b.bbox) for b in line]  # sorted by x1
        if len(line) < 2 or (page_height > 0.0 and max(r[3] for r in boxes) <= page_height * 0.1):
            continue
        if boxes[0][0] > page_width * 0.45 or boxes[-1][2] < page_width * 0.55:
            continue
        gaps = [
            max(0.0, c[0] - a[2])
            for a, c in pairwise(boxes)
            if a[2] <= page_width * 0.55 and c[0] >= page_width * 0.45
        ]
        if any(_crosses_page_midline(r[0], r[2], page_width) for r in boxes) or (
            gaps and max(gaps) <= page_width * 0.003
        ):
            count += 1
            if count >= 2:
                return True
    return False


def _sort_key(first: Block, box: Box4, two_column_layout: bool):
    x1, y1, _, _ = box_to_xyxy(box)
    return (float(first.page_index or 0), float(block_column(first) if two_column_layout else 0), y1, x1)


def _same_layout_region(first: Block, second: Block, line_box: Box4, two_column_layout: bool, strict_columns: bool) -> bool:
    w = _width_of(first.image_size if first.image_size is not None else second.image_size)
    inline = _is_inline_formula_like(first) or _is_inline_formula_like(second)
    display = _is_display_formula_like(first) or _is_display_formula_like(second)
    same_column = block_column(first) == block_column(second)
    # in two columns an inline formula joins a line of the other column only when it spans the page
    # middle itself
    if (
        two_column_layout
        and not strict_columns
        and not same_column
        and inline
        and w is not None
        and not any(
            _is_inline_formula_like(b) and box_to_xyxy(b.bbox)[0] < w / 2.0 < box_to_xyxy(b.bbox)[2]
            for b in (first, second)
        )
    ):
        return False
    if (first.page_index or 0) != (second.page_index or 0):
        return False
    if not two_column_layout:
        return not display
    if strict_columns and display:
        return same_column and any(b.kind == "text" and is_formula_label_text(b.text) for b in (first, second))
    if same_column:
        return True
    if strict_columns or not inline or w is None:
        return False
    lx1, _, lx2, _ = box_to_xyxy(line_box)
    sx1, _, sx2, _ = box_to_xyxy(second.bbox)
    gap = max(0.0, max(lx1, sx1) - min(lx2, sx2))
    return y_overlap_ratio(line_box, second.bbox) >= 0.45 and gap <= float(w) * 0.08


def _group_refs(blocks: list[Block], image_size: Size | None, two_column_layout: bool | None, strict_columns: bool) -> list[list[Block]]:
    two = two_column_layout if two_column_layout is not None else _two_column_refs(blocks, image_size)
    lines: list[list[Block]] = []
    boxes: list[Box4] = []
    for block in sorted(blocks, key=lambda b: _sort_key(b, b.bbox, two)):
        best, best_overlap = None, 0.0
        for i, line in enumerate(lines):
            if _same_layout_region(line[0], block, boxes[i], two, strict_columns):
                overlap = y_overlap_ratio(boxes[i], block.bbox)
                if overlap > best_overlap:
                    best, best_overlap = i, overlap
        if best is not None and best_overlap >= 0.45:
            lines[best].append(block)
            boxes[best] = _union_box(lines[best])
        else:
            lines.append([block])
            boxes.append(_union_box([block]))
    # The line order uses each line's first block before the lines are sorted by x.
    lines.sort(key=lambda line: _sort_key(line[0], _union_box(line), two))
    return [sorted(line, key=lambda b: box_to_xyxy(b.bbox)[0]) for line in lines]


def _is_display_formula_block(b: Block, line_len: int, image_size: Size | None) -> bool:
    if b.kind == "isolated" or has_display_math_text(b.text):
        return True
    if b.kind not in ("formula", "display_formula") or line_len > 1:
        return False
    w = _width_of(image_size)
    x1, _, x2, _ = box_to_xyxy(b.bbox)
    return w is None or x2 - x1 >= float(w) * 0.35


def _is_formula(b: Block) -> bool:
    return b.kind in ("formula", "isolated", "display_formula") or b.source == "formula_rec"


def _display_line_refs(line: list[Block], image_size: Size | None) -> bool:
    if not line:
        return False
    if any(b.is_display is True for b in line):
        return all(
            b.is_display is True or b.kind in ("isolated", "display_formula") or b.role in ("formula_anchor", "formula_label")
            for b in line
        )
    formula = [b for b in line if _is_formula(b)]
    if len(formula) == 1 and all(_is_formula(b) or b.role in ("formula_anchor", "formula_label") for b in line):
        return _is_display_formula_block(formula[0], 1, image_size)
    return len(line) == 1 and _is_display_formula_block(line[0], 1, image_size)


def _line_role_refs(line: list[Block], image_size: Size | None) -> str:
    for role in ("formula_anchor", "formula_label"):
        if all(b.role == role for b in line):
            return role
    return "formula" if _display_line_refs(line, image_size) else "paragraph"


def annotate_blocks(blocks: list[Block], image_size: Size | None) -> list[Block]:
    """Groups the blocks into lines and fills ``image_size``, ``line_id``, ``reading_order``,
    ``is_display``, ``role``, ``column`` and ``confidence_flags`` (``low_score`` below 0.55). Blocks come
    out (as new objects) in reading order."""
    seeded = [b.copy() for b in blocks]
    for b in seeded:
        if b.image_size is None:
            b.image_size = image_size
    two = _two_column_refs(seeded, image_size)
    out = []
    for line_id, line in enumerate(_group_refs(seeded, image_size, two, False)):
        column = _line_column(line, _union_box(line), two)
        role = _line_role_refs(line, image_size)
        display = _display_line_refs(line, image_size)
        for b in line:
            n = b.copy()
            n.line_id = b.line_id if b.line_id is not None else line_id
            n.reading_order = b.reading_order if b.reading_order is not None else len(out)
            if b.role in ("formula_anchor", "formula_label"):
                n.is_display = False
            else:
                n.is_display = b.is_display if b.is_display is not None else display
            if not b.role:
                formula = display or b.kind in ("isolated", "display_formula", "formula", "embedding", "inline_formula")
                n.role = "formula" if formula else role or "paragraph"
            n.column = b.column if b.column is not None else column
            n.confidence_flags = sorted(set(b.confidence_flags) | ({"low_score"} if b.score < 0.55 else set()))
            out.append(n)
    return out


def _is_formula_adjacent(b: Block, formulas: list[Block], image_size: Size | None) -> bool:
    bx1, by1, bx2, by2 = box_to_xyxy(b.bbox)
    block_height = max(1.0, by2 - by1)
    w = _width_of(image_size)
    page_width = float(w) if w is not None else 0.0
    for f in formulas:
        fx1, fy1, fx2, fy2 = box_to_xyxy(f.bbox)
        vertical_gap = max(0.0, max(fy1 - by2, by1 - fy2))
        overlaps_x = max(0.0, min(bx2, fx2) - max(bx1, fx1)) >= min(bx2 - bx1, fx2 - fx1) * 0.1
        center_close = page_width > 0.0 and abs((bx1 + bx2) / 2.0 - (fx1 + fx2) / 2.0) <= page_width * 0.16
        beside = page_width > 0.0 and min(abs(bx2 - fx1), abs(fx2 - bx1)) <= page_width * 0.06
        if vertical_gap <= block_height * 2.2 and (overlaps_x or center_close or beside):
            return True
        if y_overlap_ratio(b.bbox, f.bbox) >= 0.15 and (overlaps_x or beside):
            return True
    return False


def _resolve_conflicts_base(blocks: list[Block], image_size: Size | None) -> list[Block]:
    """Upstream's rules: short text next to a formula becomes a label (``(1)``) or anchor (``where``),
    text that a formula covers (>= 82 % of its area) is dropped."""
    formulas = [b for b in blocks if _is_conflict_formula(b)]
    out = []
    for b in blocks:
        n = b.copy()
        text = b.text.strip()
        if not formulas or _is_conflict_formula(b) or b.kind != "text":
            out.append(n)
            continue
        label, anchor = is_formula_label_text(text), is_formula_anchor_text(text)
        if (label or anchor) and _is_formula_adjacent(b, formulas, image_size):
            n.role = n.role or ("formula_label" if label else "formula_anchor")
            out.append(n)
        elif text and (label or anchor or not any(overlap_ratio(b.bbox, f.bbox) >= 0.82 for f in formulas)):
            out.append(n)
    return out


def resolve_formula_text_conflicts(blocks: list[Block], image_size: Size | None) -> list[Block]:
    """Upstream ``resolve_formula_text_conflicts``, then the page reader's rules, in this order:

    - text like ``(1)``, ``(2.7)`` or ``（3a）`` with no role, beside a display formula's right edge
      (at least half its height overlapping it, starting no more than a quarter of its height left
      of the formula's right edge) becomes a ``formula_label``;
    - ``[]``, ``()``, ``||`` or ``|`` as text touching a display formula on its line is dropped, and
      so is one Latin letter touching a display's left edge (a misread bracket);
    - a ``formula_label`` left of the nearest formula on its line is a list number: no role;
    - a display formula with (non-label, at least 2 characters) text ending just left of it on its
      line becomes inline (``embedding``).

    Returns new block objects; the input is not changed.
    """
    resolved = _resolve_conflicts_base(blocks, image_size)

    def overlap(a, b) -> float:
        return min(a[3], b[3]) - max(a[1], b[1])

    displays = [box_to_xyxy(b.bbox) for b in resolved if b.kind in ("isolated", "display_formula")]
    formulas = [box_to_xyxy(b.bbox) for b in resolved if b.source == "formula_rec"]
    out: list[Block] = []
    for b in resolved:
        if b.kind != "text":
            out.append(b)
            continue
        t = box_to_xyxy(b.bbox)
        h = max(1.0, t[3] - t[1])
        text = b.text.strip()
        if _BRACKETS_RE.match(text) and any(
            min(abs(t[2] - f[0]), abs(f[2] - t[0])) <= 0.5 * h and overlap(t, f) > 0.5 * h for f in displays
        ):
            continue
        # one Latin letter touching a display formula's left edge: a misread bracket or rule, not text
        if len(text) == 1 and text in ascii_letters and any(abs(f[0] - t[2]) <= 0.5 * h and overlap(t, f) > 0.5 * h for f in displays):
            continue
        if not b.role and _PAREN_LABEL_RE.match(text) and any(overlap(t, f) >= 0.5 * h and t[0] >= f[2] - 0.25 * h for f in displays):
            b.role = "formula_label"
        elif b.role == "formula_label":
            center = (t[0] + t[2]) / 2.0
            nearest = min((f for f in formulas if overlap(t, f) > 0.0), key=lambda f: abs((f[0] + f[2]) / 2.0 - center), default=None)
            if nearest is not None and center < (nearest[0] + nearest[2]) / 2.0:
                b.role = ""
        out.append(b)
    texts = [
        box_to_xyxy(b.bbox)
        for b in out
        if b.kind == "text" and b.role not in ("formula_label", "formula_anchor") and len(b.text.strip()) >= 2
    ]
    for b in out:
        f = box_to_xyxy(b.bbox)
        if b.kind == "isolated" and any(
            t[2] <= f[0] + 0.5 * max(1.0, t[3] - t[1])
            and f[0] - t[2] <= 2.5 * max(1.0, t[3] - t[1])
            and overlap(t, f) >= 0.6 * max(1.0, t[3] - t[1])
            for t in texts
        ):
            b.kind = "embedding"
    return out


def merged_text_lines(blocks: list[Block]) -> list[list[Block]]:
    """The printed lines of the page in reading order (upstream ``merge_blocks_text``'s grouping):
    blocks with empty (stripped) text dropped, lines left empty dropped."""
    return [kept for line in _group_refs(list(blocks), None, None, False) if (kept := [b for b in line if b.text.strip()])]
