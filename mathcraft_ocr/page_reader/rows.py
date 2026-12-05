"""A formula image split into its rows (the lines of an aligned derivation, of ``align``, of a gathered
display), each read like a one-line formula: the recogniser reads one line well and a tall stack badly
(on the Kardar set the true rows read one by one are exact for 54 % of the multi-line formulas, the whole
image for 38 %). A row must be a whole line, though: a fraction's numerator and denominator, an operator's
limits, a script, belong to their line. As in line finding of Tesseract/OCRopus and InftyReader:

1. Ink pieces (8-connected) and the formula's scale (median height of its glyph-size pieces).
2. Candidate cuts: valleys of the ink row profile.
3. A cut is refused when a large piece crosses it (a brace, a tall bracket, an integral) or when it parts
   a structure: a fraction bar from its numerator or denominator, a big operator from its limits.
4. Every row must have a glyph of the line's size; a strip of small pieces only joins the nearer neighbour.
5. Each piece goes to the row its middle lies in; a row image holds its own pieces only, on white.
"""

from __future__ import annotations

from itertools import pairwise

import cv2
import numpy as np

from ._num import Components
from .formula_lines import FormulaLineCrop
from .ink import row_bands
from .prep import ink as prep_ink


class Piece:
    """One 8-connected ink piece: ``[x1, x2) x [y1, y2)`` and its pixel count."""

    __slots__ = ("area", "h", "mid_x", "mid_y", "w", "x1", "x2", "y1", "y2")

    def __init__(self, x1: int, y1: int, x2: int, y2: int, area: int) -> None:
        self.x1, self.y1, self.x2, self.y2, self.area = x1, y1, x2, y2, area
        self.h, self.w = y2 - y1, x2 - x1
        self.mid_y, self.mid_x = (y1 + y2) / 2.0, (x1 + x2) / 2.0


def _median(v: list[float]) -> float:
    return sorted(v)[len(v) // 2] if v else 0.0


def is_bar(p: Piece, scale: float) -> bool:
    """A horizontal bar (fraction bar, overline): flat and wide against the scale."""
    return p.w >= 3 * p.h and p.h <= max(0.3 * scale, 3.0) and p.w >= max(0.45 * scale, 4.0)


def is_hbrace(p: Piece, scale: float) -> bool:
    """A horizontal brace or long arrow (over/underbrace, ``\\xrightarrow``): much wider than high."""
    return p.w >= 4 * p.h and p.w >= 3.0 * scale and p.h <= 1.3 * scale


def bound_region(b: Piece, pieces: list[Piece], reach: float, small_only: float | None, scale: float) -> tuple[int, int]:
    """``[top, bottom)`` of the structure a binder holds together (a fraction bar with its numerator and
    denominator, a big operator with its limits): the nearest glyphs over its columns within ``reach``
    above and below (full-size glyphs only within about half of it when ``small_only`` is set) and those
    level with them, then the pieces overlapping what was taken, never across a blank gap."""
    overs = [p for p in pieces if b.x1 <= p.mid_x <= b.x2 and p.w <= b.w + 2 and p.h >= 3 and p.w < 3 * max(p.h, 1) + 3]

    def near(gap) -> tuple[list[tuple[int, Piece]], float]:
        lim = [(g, p) for p in overs if (g := gap(p)) is not None and g <= (0.55 * reach if small_only is not None and p.h > small_only else reach)]
        return lim, min((g for g, _ in lim), default=0) + 0.33 * scale

    ups, up_lim = near(lambda p: b.y1 - p.y2 if p.y2 <= b.y1 else None)
    downs, down_lim = near(lambda p: p.y1 - b.y2 if p.y1 >= b.y2 else None)
    top = min([b.y1] + [p.y1 for g, p in ups if g <= up_lim])
    bottom = max([b.y2] + [p.y2 for g, p in downs if g <= down_lim])
    cols = [p for p in pieces if p.x2 > b.x1 and p.x1 < b.x2]
    while True:
        t0, b0 = top, bottom
        for p in cols:
            if p.y1 < top < p.y2:
                top = p.y1
            if p.y1 < bottom < p.y2:
                bottom = p.y2
        if (top, bottom) == (t0, b0):
            return top, bottom


def limit_group(op: Piece, pieces: list[Piece], reach: float, scale: float, below: bool) -> tuple[int, int] | None:
    """``[top, bottom)`` of a big operator with its limit line above or below: the script-size pieces
    nearest to it within ``reach`` over its columns, grown sideways along their line (no wider gap than half
    the scale), kept when the line is centred on the operator and not much wider than it."""

    def gap(p: Piece) -> float | None:
        if below:
            return p.y1 - op.y2 if p.y1 >= op.y2 else None
        return op.y1 - p.y2 if p.y2 <= op.y1 else None

    side = [p for p in pieces if p.h <= 0.8 * scale and gap(p) is not None]
    near = [(p, g) for p in side if p.x2 > op.x1 and p.x1 < op.x2 and (g := gap(p)) <= reach]
    nearest = min((g for _, g in near), default=0)
    seeds = [p for p, g in near if g <= nearest + 0.33 * scale]
    if not seeds:
        return None
    x1, x2 = min(p.x1 for p in seeds), max(p.x2 for p in seeds)
    y1, y2 = min(p.y1 for p in seeds), max(p.y2 for p in seeds)
    while True:
        before = (x1, x2, y1, y2)
        for p in side:
            if p.y1 < y2 and p.y2 > y1 and p.x1 <= x2 + 0.5 * scale and p.x2 >= x1 - 0.5 * scale:
                x1, x2, y1, y2 = min(x1, p.x1), max(x2, p.x2), min(y1, p.y1), max(y2, p.y2)
        if (x1, x2, y1, y2) == before:
            break
    slack = 0.25 * op.w
    if op.x1 - slack <= (x1 + x2) / 2.0 <= op.x2 + slack and x2 - x1 <= 4 * max(op.w, 1):
        return (op.y1, y2) if below else (y1, op.y2)
    return None


def _dilate3(mask: np.ndarray) -> np.ndarray:
    """Any set pixel in the 3x3 neighbourhood (clipped at the borders)."""
    return cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def _row_image(src: np.ndarray, row_map: np.ndarray, labelled: np.ndarray, r: int, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Row ``r``'s image inside ``bbox``: own ink and the light rim around it (blank pixels next to own
    ink); everything else white. ``row_map`` is each pixel's row (-1 for none)."""
    h, w = row_map.shape
    x1, y1, x2, y2 = bbox
    ya, xa = max(0, y1 - 1), max(0, x1 - 1)  # the neighbourhoods reach one pixel beyond the crop
    win = np.s_[ya : min(h, y2 + 1), xa : min(w, x2 + 1)]
    own = row_map[win] == r
    keep = np.where(labelled[win], own, _dilate3(own) | ~_dilate3(labelled[win] & ~own))
    keep = keep[y1 - ya : y2 - ya, x1 - xa : x2 - xa]
    return np.where(keep[:, :, None], src[y1:y2, x1:x2], np.uint8(255)).astype(np.uint8)


def split_rows(rgb: np.ndarray) -> list[FormulaLineCrop]:
    """The rows of a formula image (light background); empty when it has fewer than two."""
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return []
    ink = prep_ink(rgb)
    comps = Components(ink, eight=True)
    keep = [i for i in range(comps.count) if comps.area[i] >= 3]  # specks are not glyphs
    pieces = [Piece(*(int(v) for v in (comps.x1[i], comps.y1[i], comps.x2[i] + 1, comps.y2[i] + 1, comps.area[i]))) for i in keep]
    if len(pieces) < 2:
        return []
    # the line's glyph size: the median height of the taller half of the letter-like pieces (scripts,
    # dots and minus signs make up much of the lower half; thin delimiters and bars are not glyph-sized)
    hs = [float(p.h) for p in pieces if not is_bar(p, 1e9) and p.h >= 3 and 3 * p.w >= p.h]
    mid = _median(hs)
    scale = max(_median([v for v in hs if v >= mid]), 6.0)

    # 2. valleys of the row profile: the emptiest row of each inner valley, its middle on ties
    prof = np.count_nonzero(ink, axis=1)
    low = max(0.15 * _median([float(v) for v in prof if v > 0]), 1.0)
    cuts = []
    for a, b in row_bands(prof <= low):
        if a > 0 and b < h - 1:
            rows = np.flatnonzero(prof[a : b + 1] == prof[a : b + 1].min())
            cuts.append(a + int(rows[len(rows) // 2]))

    # 3. refused cuts
    def large(p: Piece) -> bool:
        return p.h > 1.4 * scale and not is_bar(p, scale)

    bound: list[tuple[int, int]] = []
    for p in pieces:
        if is_bar(p, scale):
            # a short bar holds only what sits right on it (a minus sign has glyphs a line away); a long
            # display fraction's denominator may sit a glyph's height under it
            t, b = bound_region(p, pieces, 1.3 * scale if p.w >= 2.0 * scale else 0.6 * scale, None, scale)
            if t < p.y1 and b > p.y2:
                bound.append((t, b))
        elif is_hbrace(p, scale):
            # an over/underbrace holds what it spans and its label
            t, b = bound_region(p, pieces, 1.3 * scale, None, scale)
            if t < p.y1 or b > p.y2:
                bound.append((t, b))
        elif (
            large(p)
            and p.w * 2 >= p.h
            and not any(p.x1 < q.mid_x < p.x2 and p.y1 < q.mid_y < p.y2 and q.area < p.area for q in pieces)
        ):
            # a big operator (wide: sum, product; a delimiter or an integral is narrow, a radical holds its
            # radicand inside) holds its limits, also a limit line wider than it (`\sum_{\{n_k\}}`)
            t, b = bound_region(p, pieces, 0.9 * scale, 0.8 * scale, scale)
            for lg in (limit_group(p, pieces, 0.9 * scale, scale, below) for below in (False, True)):
                if lg is not None:
                    t, b = min(t, lg[0]), max(b, lg[1])
            bound.append((t, b))

    # a large piece holds the lines on both sides when it reaches well into both (a third of the glyph
    # size); the tip of an integral or bracket poking into the gap does not
    reach = int(scale / 3.0)
    larges = [p for p in pieces if large(p)]
    cuts = [
        c
        for c in cuts
        if not any(p.y1 + reach < c and p.y2 > c + 1 + reach for p in larges) and not any(t < c and b > c + 1 for t, b in bound)
    ]
    if not cuts:
        return []

    # 4. bands, each with a glyph of the line's size; small-only strips join the nearer neighbour
    edges = [0, *cuts, h]
    while True:
        bands = list(pairwise(edges))
        if len(bands) < 2:
            return []
        members = [[p for p in pieces if a <= p.mid_y < b] for a, b in bands]
        # gaps[k]: the ink gap between bands k - 1 and k
        tops = [min((p.y1 for p in m), default=a) for m, (a, _) in zip(members, bands)]
        bottoms = [max((p.y2 for p in m), default=b) for m, (_, b) in zip(members, bands)]
        gaps = [float("inf"), *(t - b for b, t in zip(bottoms, tops[1:])), float("inf")]
        # a strip of scripts: no glyph of the line's size, and hanging on a neighbour (closer than a row
        # gap); a line of small glyphs (`= a^2.`) at a row's distance is a line
        weak = [
            k
            for k, m in enumerate(members)
            if not any(p.h >= 0.75 * scale and not is_bar(p, scale) and not is_hbrace(p, scale) for p in m)
            and (min(gaps[k], gaps[k + 1]) <= 0.4 * scale or not m)
        ]
        if not weak:
            break
        k = weak[0]  # joins the neighbour with the smaller ink gap
        del edges[k if gaps[k] <= gaps[k + 1] else k + 1]

    # 5. each piece to the row its middle lies in; a row image holds its pieces only
    piece_row = np.full(comps.count + 1, -1, dtype=np.int64)
    rows_of = [next((i for i, (a, b) in enumerate(bands) if a <= p.mid_y < b), len(bands) - 1) for p in pieces]
    piece_row[[i + 1 for i in keep]] = rows_of
    row_map = piece_row[comps.labels]
    out = []
    for r in range(len(bands)):
        mine = [p for p, pr in zip(pieces, rows_of) if pr == r]
        if not mine:
            return []
        # each row cropped with 4 px around its pieces
        x1, y1 = max(0, min(p.x1 for p in mine) - 4), max(0, min(p.y1 for p in mine) - 4)
        x2, y2 = min(max(p.x2 for p in mine) + 4, w), min(max(p.y2 for p in mine) + 4, h)
        img = _row_image(rgb[:, :, :3], row_map, comps.labels != 0, r, (x1, y1, x2, y2))
        out.append(FormulaLineCrop(image=img, bbox=(x1, y1, x2, y2)))
    return out
