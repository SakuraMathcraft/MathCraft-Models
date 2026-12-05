"""Chinese inside a formula (``\\text{当 } x \\geq 0 \\text{ 时}``, ``F_{\\text{合}}``).

The formula recogniser has no Chinese characters, so it reads one as look-alike symbols that often
break the math next to it. The text detector's boxes are cut into ink segments, the text recogniser
reads each segment and gives every character's centre, and the Chinese characters are mapped onto
the segment's ink and joined into runs. Each character is painted over with a placeholder glyph
(a star, then a square when the star reading does not fit), the formula is read, and the placeholder
tokens are replaced by ``\\text{run}`` in reading order (30 formulas with Chinese: 1/30 correct read
whole, 28-29/30 with placeholders).
"""

from __future__ import annotations

import math
import re
import sys
from collections import namedtuple
from dataclasses import dataclass, replace
from enum import Enum

import cv2
import numpy as np

from . import prep
from ._num import Components, median_f64, round_half_away_scalar, sum_seq
from .models import TextRecognizer

Rect = tuple[int, int, int, int]


@dataclass
class Region:
    """A run of Chinese characters, ``[x1, x2) x [y1, y2)`` in image pixels."""

    x1: int
    y1: int
    x2: int
    y2: int
    text: str

    def marks(self) -> int:
        """Placeholders :func:`paint_with` draws for the region: one per character (one per region
        read 68 against 100 of 200)."""
        return max(len(self.text), 1)


class Glyph(Enum):
    Star = "star"
    Square = "square"


GLYPHS = (Glyph.Star, Glyph.Square)  # the order the glyphs are tried in
ROUNDS = 2  # rounds of placeholder shapes tried (see :func:`assign`)
MIN_CONF = 0.6
WEAK_CONF = 0.25  # a weaker character joins when a neighbour in its segment is accepted
FALLBACK_CONF = 0.9  # characters found only in fallback places need this reading
# shapes math symbols are read as (+ as 十, = as 二, a box as 口): alone they need a near-certain reading
CONFUSABLE = "一二三十口日丨丶八人入工土干于〇卜匚冂凵乙几儿冖亠丿乛"
PAD = 3
_K3 = np.ones((3, 3), np.uint8)
_Char = namedtuple("_Char", "x1 y1 x2 y2 text conf seg idx primary")


def is_ideograph(c: str) -> bool:
    o = ord(c)
    return 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF


def _ideo(c) -> bool:
    return bool(c.text) and is_ideograph(c.text[0])


def _dilate3(mask: np.ndarray) -> np.ndarray:
    """Whether any pixel of the 3x3 neighbourhood (clipped at the borders) is set."""
    return cv2.dilate(mask.astype(np.uint8), _K3).astype(bool)


def runs(flags) -> list[tuple[int, int]]:
    """``[start, end)`` of the true runs."""
    e = np.flatnonzero(np.diff(np.asarray(flags, dtype=bool).ravel(), prepend=False, append=False)).tolist()
    return list(zip(e[::2], e[1::2]))


def bands(flags, gap: int) -> list[tuple[int, int]]:
    """Runs with gaps shorter than ``gap`` closed."""
    out: list[tuple[int, int]] = []
    for a, b in runs(flags):
        if out and a - out[-1][1] < gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def glyph_candidates(rgb: np.ndarray) -> list[Rect]:
    """Glyph-size places that may hold a Chinese character the text detector gave no box of its own
    (``t_{初}``): single ink pieces, roughly square, between script size and a little over glyph
    size, padded by a pixel; read only where nothing else found a character."""
    c = Components(prep.ink(rgb))
    h, w = c.labels.shape
    x1, y1, x2, y2 = c.x1.tolist(), c.y1.tolist(), (c.x2 + 1).tolist(), (c.y2 + 1).tolist()
    heights = sorted(b - a for a, b in zip(y1, y2) if b - a >= 3)
    if not heights:
        return []
    scale = max(heights[len(heights) * 3 // 4], 6)
    out: list[Rect] = []
    for a, b, cc, d in zip(x1, y1, x2, y2):
        p = (max(a - 1, 0), max(b - 1, 0), min(cc + 1, w), min(d + 1, h))
        if 0.45 * scale <= d - b <= 1.3 * scale and 0.6 * (d - b) <= cc - a <= 1.6 * (d - b) and p not in out:
            out.append(p)
    return out


def segments(ink: np.ndarray, b: Rect, depth: int, edge: tuple[int, int], out: list[Rect]) -> None:
    """XY cut of a text box into ink segments; row bands touching the box's own edge and much lower
    than the tallest are pieces of a neighbouring line and are dropped."""
    x1, y1, x2, y2 = b
    nz = np.flatnonzero(ink[y1:y2, x1:x2].any(axis=1))
    if not nz.size:
        return
    g = min(float(nz[-1] - nz[0] + 1), 40.0)
    col_gap, row_gap = max(round(0.2 * g), 3), max(round(0.12 * g), 3)
    for a, bb in bands(ink[y1:y2, x1:x2].any(axis=0), col_gap):
        xa, xb = x1 + a, x1 + bb
        row_bands = bands(ink[y1:y2, xa:xb].any(axis=1), row_gap)
        if not row_bands:
            continue
        tall = max(e - d for d, e in row_bands)
        keep = [(d, e) for d, e in row_bands if not ((y1 + d == edge[0] or y1 + e == edge[1]) and e - d < 0.5 * tall)]
        if not keep:
            continue
        d, e = keep[0][0], keep[-1][1]
        if depth < 3 and len(keep) > 1:
            for d, e in keep:
                segments(ink, (xa, y1 + d, xb, y1 + e), depth + 1, edge, out)
        elif depth < 3 and len(keep) < len(row_bands):
            segments(ink, (xa, y1 + d, xb, y1 + e), depth + 1, edge, out)
        else:
            cols = ink[y1 + d : y1 + e, xa:xb].any(axis=0)
            c = np.flatnonzero(cols)
            c0, c1 = (int(c[0]), int(c[-1]) + 1) if c.size else (0, cols.size)
            out.append((xa + c0, y1 + d, xa + c1, y1 + e))


def find_regions(rgb: np.ndarray, boxes: list[Rect], fallback: list[Rect], rec: TextRecognizer) -> list[Region]:
    """Chinese runs in ``rgb`` in reading order. ``boxes``: the text detector's boxes ``(x1, y1, x2,
    y2)``; ``fallback``: places read last, whose characters need a near-certain reading and never
    displace one found in ``boxes``."""
    ink = prep.ink(rgb)
    cache: dict = {}
    first = _find_with_ink(rgb, ink, boxes, fallback, rec, cache)
    if not first:
        return first
    # long horizontal strokes (fraction bars, arrows, over- and underlines) are no part of a character
    min_len = max(round(1.4 * median_f64([r.y2 - r.y1 for r in first])), 8)
    cleaned = ink.copy()
    for y in np.flatnonzero(ink.any(axis=1)):
        for a, b in runs(ink[y]):
            if b - a >= min_len:
                cleaned[y, a:b] = False
    if np.array_equal(cleaned, ink):
        return first
    return _find_with_ink(rgb, cleaned, boxes, fallback, rec, cache)


def _bgr_crop(rgb: np.ndarray, rect: Rect) -> np.ndarray:
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = rect
    return np.ascontiguousarray(rgb[max(y1 - PAD, 0) : min(y2 + PAD, h), max(x1 - PAD, 0) : min(x2 + PAD, w), ::-1])


def any_chinese(rgb: np.ndarray, boxes: list[Rect], rec: TextRecognizer) -> bool:
    """Whether any text box, read whole, holds a Chinese character read with :data:`MIN_CONF`: the
    cheap test before the boxes are cut into segments and read one by one."""
    crops = [_bgr_crop(rgb, b) for b in boxes if b[2] > b[0] + 2 and b[3] > b[1] + 2]
    return bool(crops) and any(c.conf >= MIN_CONF and _ideo(c) for cs in rec.recognize_chars(crops) for c in cs)


def _read_segments(rgb: np.ndarray, segs: list[Rect], rec: TextRecognizer, cache: dict) -> list:
    """Readings of ``segs`` through ``cache`` (the missing ones read in one batch, each on its own)."""
    missing = [s for s in segs if s not in cache]
    if missing:
        cache.update(zip(missing, rec.recognize_chars([_bgr_crop(rgb, s) for s in missing])))
    return [list(cache[s]) for s in segs]


def _find_with_ink(rgb, ink, boxes, fallback, rec, cache) -> list[Region]:
    h0, w0 = rgb.shape[:2]
    segs: list[Rect] = []

    def add(rects) -> None:
        for x1, y1, x2, y2 in rects:
            x2, y2 = min(x2, w0), min(y2, h0)
            if x2 >= x1 + 3 and y2 >= y1 + 3:
                found: list[Rect] = []
                segments(ink, (x1, y1, x2, y2), 0, (y1, y2), found)
                segs.extend(s for s in found if s not in segs)

    add(boxes)
    n_primary = len(segs)
    add(fallback)
    if not segs:
        return []
    read = _read_segments(rgb, segs[:n_primary], rec, cache)
    # the fallback places are read only where the other places found Chinese
    if n_primary < len(segs) and any(c.conf >= MIN_CONF and _ideo(c) for flat in read for c in flat):
        read.extend(_read_segments(rgb, segs[n_primary:], rec, cache))
    chars: list[_Char] = []
    for si, (s, flat) in enumerate(zip(segs, read)):
        primary = si < n_primary
        cjk = [_ideo(c) for c in flat]
        clusters = [(s[0] + a, s[0] + b) for a, b in runs(ink[s[1] : s[3], s[0] : s[2]].any(axis=0))]
        if not any(cjk) or not clusters:
            continue
        lone = sum(cjk) == 1
        sure = MIN_CONF if primary else FALLBACK_CONF
        strong = {
            i
            for i, c in enumerate(flat)
            if cjk[i] and c.conf >= sure and not (lone and c.text[0] in CONFUSABLE and c.conf < 0.97)
        }
        weak = {
            i
            for i, c in enumerate(flat)
            if primary and cjk[i] and c.conf >= WEAK_CONF and (i - 1 in strong or i + 1 in strong)
        }
        sx1, segh = max(s[0] - PAD, 0), float(s[3] - s[1])
        for idx in sorted(strong | weak):
            c = flat[idx]
            cx = sx1 + c.x
            # the glyph height: ink rows in a narrow window around the centre
            wa = int(max(cx - 0.15 * segh, s[0]))
            wb = max(int(min(cx + 0.15 * segh + 1.0, s[2])), wa)
            rr = np.flatnonzero(ink[s[1] : s[3], wa:wb].any(axis=1))
            if not rr.size:
                continue
            gh = float(rr[-1] - rr[0] + 1)
            lo, hi = cx - 0.6 * gh, cx + 0.6 * gh
            parts = []
            for a, b in clusters:
                if b - a > 1.5 * gh:  # several glyphs run together: the window's share
                    a, b = max(a, int(lo)), min(b, int(max(hi, 0.0)) + 1)
                    if b > a:
                        parts.append((a, b))
                elif lo <= (a + b) / 2.0 <= hi:
                    parts.append((a, b))
            # a cluster also holding a neighbouring non-Chinese glyph's centre (`F_{合}`) is cut at
            # the midpoint between the two centres
            left = None if idx == 0 or cjk[idx - 1] else sx1 + flat[idx - 1].x
            right = None if idx + 1 >= len(flat) or cjk[idx + 1] else sx1 + flat[idx + 1].x
            cut = []
            for a, b in parts:
                if left is not None and a <= left < b:
                    a = max(a, math.ceil((left + cx) / 2.0))
                if right is not None and a <= right < b:
                    b = min(b, math.floor((cx + right) / 2.0))
                if b > a:
                    cut.append((a, b))
            if not cut:
                continue
            rx1, rx2 = min(p[0] for p in cut), max(p[1] for p in cut)
            # rows: the tallest ink band, small gaps inside a glyph closed
            rb = bands(ink[s[1] : s[3], rx1:rx2].any(axis=1), max(int(0.15 * gh), 2))
            if rb:
                d, e = max(rb, key=lambda x: x[1] - x[0])
                chars.append(_Char(rx1, s[1] + d, rx2, s[1] + e, c.text, c.conf, si, idx, primary))
    # one character per place (overlapping boxes read a glyph twice): the surest, fallback last;
    # the overlap counts against the smaller box
    chars.sort(key=lambda c: (not c.primary, -c.conf))
    kept: list[_Char] = []
    for c in chars:
        area = (c.x2 - c.x1) * (c.y2 - c.y1)
        if not any(
            max(min(c.x2, k.x2) - max(c.x1, k.x1), 0) * max(min(c.y2, k.y2) - max(c.y1, k.y1), 0)
            > 0.4 * min(area, (k.x2 - k.x1) * (k.y2 - k.y1))
            for k in kept
        ):
            kept.append(c)
    # runs, left to right: a character joins the run it follows in its segment or touches on its line
    kept.sort(key=lambda c: (c.x1, c.y1))
    regions: list[list] = []  # [region, segment, last index]
    for c in kept:
        for entry in regions:
            p, seg, last = entry
            ov, gap = min(c.y2, p.y2) - max(c.y1, p.y1), c.x1 - p.x2
            hp, hc = p.y2 - p.y1, c.y2 - c.y1
            if (seg == c.seg and c.idx == last + 1) or (ov > 0.5 * min(hp, hc) and -2 <= gap <= 0.3 * max(hp, hc)):
                p.x1, p.y1, p.x2, p.y2 = min(p.x1, c.x1), min(p.y1, c.y1), max(p.x2, c.x2), max(p.y2, c.y2)
                p.text += c.text
                entry[1:] = [c.seg, c.idx]
                break
        else:
            regions.append([Region(c.x1, c.y1, c.x2, c.y2, c.text), c.seg, c.idx])
    return reading_order([r[0] for r in regions])


def reading_order(regions: list[Region]) -> list[Region]:
    """Lines = regions chained by vertical overlap (a superscript joins its line; the rows of a
    ``cases`` stay apart), top to bottom; in a line left to right, and of two regions above each
    other (numerator, denominator) the upper first."""
    n = len(regions)
    line = list(range(n))

    def root(i: int) -> int:
        while line[i] != i:
            line[i] = line[line[i]]
            i = line[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if max(regions[i].y1, regions[j].y1) < min(regions[i].y2, regions[j].y2):
                ri, rj = root(i), root(j)
                line[ri] = rj
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    out: list[Region] = []
    for g in sorted(groups.values(), key=lambda g: min(regions[i].y1 for i in g)):
        g = sorted(g, key=lambda i: (regions[i].x1, regions[i].y1))
        for k in range(1, len(g)):
            j = k
            while j > 0:
                a, b = regions[g[j - 1]], regions[g[j]]
                if max(min(a.x2, b.x2) - max(a.x1, b.x1), 0) > 0.3 * min(a.x2 - a.x1, b.x2 - b.x1) and b.y1 < a.y1:
                    g[j - 1], g[j] = g[j], g[j - 1]
                    j -= 1
                else:
                    break
        out.extend(replace(regions[i]) for i in g)
    return out


def assign(n: int, round: int) -> list[Glyph]:
    """The placeholder shape of each region in round ``round``: one shape per round (star, then
    square; alternating shapes between neighbours read worse, 63 against 68 of 200)."""
    return [GLYPHS[round % len(GLYPHS)]] * n


def paint_with(rgb: np.ndarray, regions: list[Region], glyphs: list[Glyph]) -> np.ndarray:
    """Paints each region with its own placeholder shape; returns a new image."""
    out = np.array(rgb, dtype=np.uint8, copy=True)
    h, w = rgb.shape[:2]
    # ink pieces mostly outside every region (the arm of W over W_{有用}) and their anti-aliased rim
    # are kept when the region's rectangle is wiped
    comps = Components(prep.ink(rgb))
    labels, n = comps.labels, comps.count
    total = np.bincount(labels.ravel(), minlength=n + 1)
    near = np.zeros((h, w), dtype=bool)
    for r in regions:
        near[max(r.y1 - 1, 0) : r.y2 + 1, max(r.x1 - 1, 0) : r.x2 + 1] = True
    inside = np.bincount(labels[near], minlength=n + 1)
    keep_piece = inside.astype(np.float64) < 0.7 * total.astype(np.float64)
    keep_piece[0] = False
    kept = _dilate3(keep_piece[labels])
    for r, glyph in zip(regions, glyphs):
        # the background: per channel median of the ring just outside the region
        rx1, ry1, rx2, ry2 = max(r.x1 - 2, 0), max(r.y1 - 2, 0), min(r.x2 + 2, w), min(r.y2 + 2, h)
        ys, xs = np.arange(ry1, ry2)[:, None], np.arange(rx1, rx2)[None, :]
        ring = rgb[ry1:ry2, rx1:rx2][(ys + 1 < r.y1) | (ys > r.y2) | (xs + 1 < r.x1) | (xs > r.x2)]
        bg = [np.float32(np.sort(ring[:, k])[len(ring) // 2] if len(ring) else 255.0) for k in range(3)]
        luma = np.float32(0.299) * bg[0] + np.float32(0.587) * bg[1] + np.float32(0.114) * bg[2]
        fg = np.float32(255.0 if luma < np.float32(128.0) else 0.0)
        wy1, wy2, wx1, wx2 = max(r.y1 - 1, 0), min(r.y2 + 1, h), max(r.x1 - 1, 0), min(r.x2 + 1, w)
        out[wy1:wy2, wx1:wx2][~kept[wy1:wy2, wx1:wx2]] = [int(v) for v in bg]
        n_marks = r.marks()
        rh, cw = float(r.y2 - r.y1), float(r.x2 - r.x1) / float(n_marks)
        size = max(round_half_away_scalar(min(0.8 * rh, 0.9 * cw) if n_marks > 1 else 0.8 * rh), 4.0)
        cy = float(r.y1 + r.y2) / 2.0
        for k in range(n_marks):
            cx = float(r.x1) + (float(k) + 0.5) * cw
            if glyph == Glyph.Star:
                pts = []
                for i in range(10):
                    ang, rad = -(math.pi / 2.0) + float(i) * math.pi / 5.0, size / (2.0 if i % 2 == 0 else 5.0)
                    pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
                _fill_polygon(out, pts, fg)
            else:
                a, b = int(round_half_away_scalar(cx - size / 2.0)), int(round_half_away_scalar(cy - size / 2.0))
                s, t = int(size), max(int(round_half_away_scalar(0.09 * size)), 1)
                yy, xx = np.arange(b, b + s)[:, None], np.arange(a, a + s)[None, :]
                edge = (yy < b + t) | (yy >= b + s - t) | (xx < a + t) | (xx >= a + s - t)
                ey, ex = np.nonzero(edge & (yy >= 0) & (xx >= 0) & (yy < h) & (xx < w))
                out[b + ey, a + ex] = int(fg)
    return out


def _fill_polygon(img: np.ndarray, pts: list[tuple[float, float]], fg: np.float32) -> None:
    """Even-odd polygon fill with 4x4 supersampled coverage."""
    h, w = img.shape[:2]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1 = max(math.floor(min(xs)), 0), min(max(math.ceil(max(xs)), 0), max(w - 1, 0))
    y0, y1 = max(math.floor(min(ys)), 0), min(max(math.ceil(max(ys)), 0), max(h - 1, 0))
    if x1 < x0 or y1 < y0:
        return
    sub = (np.arange(4, dtype=np.float64) + 0.5) / 4.0
    px = (np.arange(x0, x1 + 1, dtype=np.float64)[:, None] + sub[None, :]).ravel()
    py = (np.arange(y0, y1 + 1, dtype=np.float64)[:, None] + sub[None, :]).ravel()
    PY, PX = np.meshgrid(py, px, indexing="ij")
    inside = np.zeros(PY.shape, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for (xi, yi), (xj, yj) in zip(pts, pts[-1:] + pts[:-1]):
            inside ^= ((yi > PY) != (yj > PY)) & (PX < (xj - xi) * (PY - yi) / (yj - yi) + xi)
    hit = inside.reshape(y1 - y0 + 1, 4, x1 - x0 + 1, 4).sum(axis=(1, 3))
    region = img[y0 : y1 + 1, x0 : x1 + 1]
    v = region.astype(np.float32)
    blended = v + (fg - v) * (hit.astype(np.float32) / np.float32(16.0))[:, :, None]
    fl = np.floor(blended)
    rounded = np.clip(fl + ((blended - fl) >= np.float32(0.5)), 0, 255).astype(np.uint8)
    region[hit > 0] = rounded[hit > 0]


# Placeholders back to text

SPACE = r"(?:\\[,;:! ]|\\quad|\\qquad|~|\\hspace\s*\*?\s*\{[^{}]*\})"


def token(glyph: Glyph) -> str:
    if glyph == Glyph.Star:  # small stars are often read as card suits
        return r"\\(?:big)?star|\\(?:spade|club|heart|diamond)suit"
    return r"\\square|\\Box|\\fbox\s*\{\s*\}|\\blacksquare"


GROUPS = tuple(re.compile(rf"(?:{token(g)})(?:\s*(?:{SPACE}\s*)*(?:{token(g)}))*") for g in GLYPHS)
TOKENS = tuple(re.compile(token(g)) for g in GLYPHS)
# `\i` and `\j` (dotless letters, an error in math): a stroke left at the edge of a painted character
_LEFTOVER = re.compile(r"\s*\\[ij]\b")


def substitute_with(latex: str, regions: list[Region], glyphs: list[Glyph]) -> str | None:
    """The reading with each shape's placeholder groups replaced by ``\\text{run}``: groups handed to
    the regions of that shape by place (:func:`match_by_place`) when the counts agree, else one token
    per character in order. ``None`` when a shape's placeholders do not fit its regions."""
    swaps: list[tuple[int, int, Region]] = []
    for k, g in enumerate(GLYPHS):
        mine = [r for r, gg in zip(regions, glyphs) if gg == g]
        groups = list(GROUPS[k].finditer(latex))
        if len(groups) == len(mine):
            order = match_by_place(latex, k, [m.span() for m in groups], mine)
            order = range(len(mine)) if order is None else order
            swaps.extend((m.start(), m.end(), mine[ri]) for m, ri in zip(groups, order))
            continue
        marks = list(TOKENS[k].finditer(latex))
        if len(marks) != sum(r.marks() for r in mine):
            return None
        i = 0
        for r in mine:
            swaps.append((marks[i].start(), marks[i + r.marks() - 1].end(), r))
            i += r.marks()
    swaps.sort(key=lambda s: s[0])
    if any(swaps[j + 1][0] < swaps[j][1] for j in range(len(swaps) - 1)):
        return None
    out, last = [], 0
    for a, b, r in swaps:
        out += [latex[last:a], "\\text{" + r.text + "}"]
        last = b
    return _LEFTOVER.sub("", "".join(out) + latex[last:])


def match_by_place(latex: str, k: int, groups: list[tuple[int, int]], regions: list[Region]) -> list[int] | None:
    """Which region each placeholder group stands for, by place: the groups' places in the reading's
    layout (:func:`layout_positions`) and the regions' centres, each scaled to its own bounding box,
    paired with the least total squared distance (every pairing tried; 2 to 7 regions). ``None``:
    fall back to order."""
    n = len(groups)
    if n < 2 or n > 7:
        return None
    tokens = layout_positions(latex, k)
    ph: list[tuple[float, float]] = []
    for a, b in groups:
        inside = [t for t in tokens if a <= t[0] < b]
        if not inside:
            return None
        ph.append((sum_seq(t[1] for t in inside) / len(inside), sum_seq(t[2] for t in inside) / len(inside)))
    ph, rc = scale_places(ph, [((r.x1 + r.x2) / 2.0, (r.y1 + r.y2) / 2.0) for r in regions])
    best: list = [sys.float_info.max, []]
    perm = list(range(n))

    def cost(i: int, j: int) -> float:
        dx, dy = ph[i][0] - rc[j][0], ph[i][1] - rc[j][1]
        return dx * dx + dy * dy

    def heap(kk: int) -> None:  # Heap's algorithm over all pairings
        if kk == 1:
            c = sum_seq(cost(i, j) for i, j in enumerate(perm))
            if c < best[0] - 1e-12:
                best[:] = [c, list(perm)]
            return
        for i in range(kk):
            heap(kk - 1)
            j = i if kk % 2 == 0 else 0
            perm[j], perm[kk - 1] = perm[kk - 1], perm[j]

    heap(n)
    return best[1]


def scale_places(ph, rc):
    """Placeholder places (layout units) and region centres (pixels) on one footing: within each
    set, each axis scaled by its own spread but by at least 0.3 of the other axis's spread."""

    def scale(v):
        xs, ys = [p[0] for p in v], [p[1] for p in v]
        x0, y0, dx, dy = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
        sx, sy = max(dx, 0.3 * dy, 1e-9), max(dy, 0.3 * dx, 1e-9)
        return [((p[0] - x0) / sx, (p[1] - y0) / sy) for p in v]

    return scale(ph), scale(rc)


_TOK = re.compile(r"\\[A-Za-z]+\*?|\\.|[{}^_&]|\S")


def layout_positions(latex: str, k: int) -> list[tuple[int, float, float]]:
    """Approximate places (offset, x, y) of the placeholder tokens (shape ``k``) in a LaTeX reading,
    from a coarse layout: one unit per glyph; scripts at 0.7 size, raised or lowered; a fraction's
    numerator above its denominator; an environment's rows one under the other, cells side by side;
    the limits of ``\\sum``-like operators under and over them."""
    out: list[tuple[int, float, float]] = []
    _Layout([(m.start(), m.group()) for m in _TOK.finditer(latex)], k, out).seq(0.0, 0.0, 1.0, ())
    return out


_DELIMS = {r"\left", r"\right", r"\middle", r"\big", r"\Big", r"\bigg", r"\Bigg", r"\bigl", r"\bigr", r"\Bigl", r"\Bigr"}
_WRAPS = {
    r"\underbrace", r"\overbrace", r"\text", r"\mathrm", r"\mathbf", r"\boldsymbol", r"\mathit", r"\mathcal",
    r"\operatorname", r"\hat", r"\bar", r"\vec", r"\tilde", r"\dot", r"\overline", r"\underline", r"\mathbb",
}
_BIG_OPS = {
    r"\sum", r"\prod", r"\lim", r"\bigcup", r"\bigcap", r"\coprod", r"\max", r"\min", r"\sup", r"\inf",
    r"\bigoplus", r"\xrightarrow", r"\xleftarrow",
}


class _Layout:
    def __init__(self, toks, k, out) -> None:
        self.toks, self.k, self.out = toks, k, out
        self.record = True  # false while measuring (an environment's first pass)
        self.i = 0

    def _tok(self, i: int):
        return self.toks[i][1] if 0 <= i < len(self.toks) else None

    def seq(self, x0: float, y: float, s: float, stop) -> float:
        """A sequence up to an unmatched ``}`` (consumed) or one of ``stop``; returns the width."""
        x = x0
        while (t := self._tok(self.i)) is not None:
            if t == "}":
                self.i += 1
                break
            if t in stop or t == r"\end":
                break
            w, big_op = self.atom(x, y, s)
            wmax = w
            while self._tok(self.i) in ("^", "_"):  # scripts
                up = self._tok(self.i) == "^"
                self.i += 1
                if big_op:
                    sw = self.arg(x, y + (-1.1 if up else 1.1) * s, 0.7 * s)
                    wmax = max(wmax, sw)
                else:
                    sw = self.arg(x + w, y + (-0.45 if up else 0.45) * s, 0.7 * s)
                    wmax = max(wmax, w + sw)
            x += wmax
        return x - x0

    def arg(self, x: float, y: float, s: float) -> float:
        """One argument: a group or a single atom."""
        if self._tok(self.i) == "{":
            self.i += 1
            return self.seq(x, y, s, ())
        return self.atom(x, y, s)[0]

    def atom(self, x: float, y: float, s: float) -> tuple[float, bool]:
        """One atom at (x, y): its width and whether it is a big operator (limits under and over)."""
        if self.i >= len(self.toks):
            return 0.0, False
        off, t = self.toks[self.i]
        self.i += 1
        if TOKENS[self.k].fullmatch(t):
            if self.record:
                self.out.append((off, x + 0.5 * s, y))
            return s, False
        if t == "{":
            return self.seq(x, y, s, ()), False
        if t in (r"\frac", r"\dfrac", r"\tfrac", r"\cfrac", r"\binom"):
            a = self.arg(x, y - 0.65 * s, 0.9 * s)
            return max(a, self.arg(x, y + 0.65 * s, 0.9 * s)), False
        if t == r"\sqrt":
            if self._tok(self.i) == "[":
                while self.i < len(self.toks) and self.toks[self.i][1] != "]":
                    self.i += 1
                self.i += 1
            return 0.5 * s + self.arg(x + 0.5 * s, y, s), False
        if t == r"\begin":
            return self.env(x, y, s), False
        if t in _DELIMS:
            self.i += 1
            return 0.5 * s, False
        if t in (r"\overset", r"\stackrel", r"\underset"):
            a = self.arg(x, y + (0.9 if t == r"\underset" else -0.9) * s, 0.7 * s)
            return max(a, self.arg(x, y, s)), False
        if t in _WRAPS:
            return self.arg(x, y, s), t in (r"\underbrace", r"\overbrace")
        if t in _BIG_OPS:
            return 1.2 * s, True
        if t in (r"\,", r"\;", r"\:", r"\!", "~"):
            return 0.2 * s, False
        return (2.0 * s if t == r"\qquad" else s), False

    def env(self, x: float, y: float, s: float) -> float:
        """An environment (the ``\\begin`` already read): rows one under the other, cells side by
        side, columns aligned."""
        if self._tok(self.i) == "{":  # the name
            self.i += 1
            self.skip_group()
        nxt = self._tok(self.i + 1)
        if self._tok(self.i) == "{" and nxt is not None and all(c in "lcr|" for c in nxt):  # column spec
            self.i += 1
            self.skip_group()
        start, rows, depth = self.i, 1, 0
        for _, t in self.toks[start:]:
            if t == r"\end" and depth == 0:
                break
            depth += (t == r"\begin") - (t == r"\end")
            rows += t == "\\\\" and depth == 0
        # two passes: the widest cell of each column, then the places
        col_w: list[float] = []
        record = self.record
        for pass_ in range(2):
            self.i = start
            self.record = record and pass_ == 1
            for r in range(rows):
                ry = y + (float(r) - (float(rows) - 1.0) / 2.0) * 1.3 * s
                c = 0
                while True:
                    wcell = self.seq(x + sum_seq(wc + s for wc in col_w[:c]), ry, s, ("&", "\\\\"))
                    if pass_ == 0:
                        if len(col_w) <= c:
                            col_w.append(wcell)
                        else:
                            col_w[c] = max(col_w[c], wcell)
                    c += 1
                    t = self._tok(self.i)
                    if t in ("&", "\\\\"):
                        self.i += 1
                    if t != "&":
                        break
        self.record = record
        if self._tok(self.i) == r"\end":
            self.i += 1
            if self._tok(self.i) == "{":
                self.i += 1
                self.skip_group()
        return sum_seq(wc + s for wc in col_w)

    def skip_group(self) -> None:
        depth = 1
        while self.i < len(self.toks) and depth > 0:
            depth += (self.toks[self.i][1] == "{") - (self.toks[self.i][1] == "}")
            self.i += 1
