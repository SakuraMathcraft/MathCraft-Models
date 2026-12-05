"""Pieces of neighbouring text cut off at the edges of a capture (part of the line above or below a
formula, of the characters beside an inline one), which the recognisers read as extra rows.

A text line cut by the top or bottom edge is judged whole: it stays when at least :data:`KEEP_LINE`
of its height shows. How much shows comes from the line itself: for Latin words, the x-height body
(the densest run of rows) and a margin beyond it must show (cut at the bottom, a line also stays
when it ends on its baseline); for Chinese, the band's height against the character pitch (from the
recogniser's character steps, refined on the blank columns between cells); anything else goes when
clearly lower than the other bands with strokes crossing the edge. Lines are found without tall
pieces (an integral, a big bracket), which are never taken; a line a few pixels join to the formula
is parted at rows with little ink and judged only as text. In a capture with a text line at an
edge, a character cut by the left or right edge stays when at least :data:`KEEP_CHAR` of its width
shows. Removed pieces are painted with the border's background, anti-aliased rim included.
"""

from __future__ import annotations

import itertools
import math
from collections import namedtuple

import numpy as np

from ._num import Components, median_f64, round_half_away_scalar, sum_seq
from .cjk import _dilate3, is_ideograph, runs
from .models import RecChar, TextRecognizer
from .prep import ink as ink_mask

KEEP_LINE = 0.85  # a cut line stays when this share of its height shows
KEEP_CHAR = 0.7  # a side character stays when this share of its width shows
CJK_HEIGHT = 0.92  # ink height of a line of Chinese against its pitch
# scripts: ("latin", (body0, body1)) x-height body rows in band coordinates; ("chinese", pitch); UNKNOWN
UNKNOWN = ("unknown",)
Piece = namedtuple("Piece", "x1 y1 x2 y2 area")  # bounding box [x1, x2) x [y1, y2) and pixel count


def median(v) -> float:
    v = list(v)
    return median_f64(v) if v else 0.0


def densities(ink: np.ndarray, rows: tuple[int, int], cols: tuple[int, int]) -> list[float]:
    """Ink of each row of ``rows`` over the width of ``cols``."""
    return (ink[rows[0] : rows[1], cols[0] : cols[1]].sum(axis=1) / float(max(cols[1] - cols[0], 1))).tolist()


def latin_body(ink: np.ndarray, rows: tuple[int, int], cols: tuple[int, int]):
    """The x-height body of a band of Latin text: the one run of dense rows (over a quarter of the
    densest row), four rows at least, with two sparse rows beside it holding clearly less ink."""
    d = densities(ink, rows, cols)
    peak = max(d, default=0.0)
    rs = runs([v > 0.25 * peak for v in d])
    if len(rs) != 1 or rs[0][1] - rs[0][0] < 4 or (rs[0][0] < 2 and len(d) - rs[0][1] < 2):
        return None
    b0, b1 = rs[0]
    rest = d[:b0] + d[b1:]
    return (b0, b1) if sum_seq(rest) / float(max(len(rest), 1)) <= 0.35 * (sum_seq(d[b0:b1]) / float(b1 - b0)) else None


def words(read: list[RecChar]) -> bool:
    """Whether the recogniser read Latin words: four letters at least, and 70 % letters."""
    chars = [ch for c in read for ch in c.text if not ch.isspace()]
    letters = sum(1 for ch in chars if ch.isascii() and ch.isalpha())
    return letters >= 4 and float(letters) >= 0.7 * float(len(chars))


def cjk_cells(chars: list[RecChar]) -> list[float]:
    """Centres of ideographs and full-width punctuation (which takes a full cell)."""
    return [c.x for c in chars if c.text and (is_ideograph(c.text[0]) or "\u3000" <= c.text[0] <= "\u303f" or "\uff01" <= c.text[0] <= "\uff5e")]


def cjk_pitch(xs: list[float]):
    """The pitch of a run of Chinese characters: the median step between neighbouring cells."""
    steps = sorted(d for d in (b - a for a, b in itertools.pairwise(xs)) if d > 0.0)
    if not steps:
        return None
    # neighbouring characters make the short steps: the lower quartile; a step over a skipped
    # character counts as two
    m = steps[(len(steps) - 1) // 4]
    p = median(d / round_half_away_scalar(d / m) if d > 1.6 * m else d for d in steps)
    return p if p > 0.0 else None


def cjk_grid(blank, p0: float) -> tuple[float, float]:
    """The cell grid of a line of Chinese (``blank[d]``: column d from where the grid starts is
    blank), pitch 0.8 to 1.25 of ``p0``: the pitch and phase whose boundaries fall on blank columns
    and whose cell centres on ink most often. Returns (pitch, phase): boundaries at ``phase + k *
    pitch``."""
    blank = np.asarray(blank, dtype=bool).ravel()
    n = blank.size
    bp = np.zeros(n + 4, dtype=bool)  # columns -2 .. n + 1 (outside = not blank)
    bp[2 : 2 + n] = blank
    best = (-math.inf, p0, 0.0)
    for pi in range(91):
        p = p0 * (0.8 + 0.005 * float(pi))
        nph = math.ceil(2 * p)  # phases 0, 0.5, 1, ... below p
        steps = np.full((nph, int(n / p) + 2), p, dtype=np.float64)
        steps[:, 0] = np.arange(nph, dtype=np.float64) * 0.5
        b = np.cumsum(steps, axis=1)  # sequential: phase, phase + p, (phase + p) + p, ...
        valid = b + p <= float(n)
        c = np.clip(np.floor(b), -1, n).astype(np.int64)
        near_blank = bp[c + 1] | bp[c + 2] | bp[c + 3]
        ink_at = ~bp[np.clip(np.floor(b + 0.5 * p), -1, n).astype(np.int64) + 2]
        hits = ((near_blank.astype(np.int64) + ink_at.astype(np.int64)) * valid).sum(axis=1)
        totals = 2 * valid.sum(axis=1)
        for ph in np.flatnonzero(totals >= 4).tolist():
            score = float(hits[ph]) / float(totals[ph]) - 0.05 * abs(p / p0 - 1.0)
            if score > best[0]:
                best = (score, p, ph * 0.5)
    return best[1], best[2]


class Reader:
    def __init__(self, rec: TextRecognizer | None) -> None:
        self.rec = rec

    def read(self, rgb: np.ndarray, rows: tuple[int, int], cols: tuple[int, int]) -> list[RecChar]:
        """The characters the text recogniser reads in ``rgb[rows, cols]`` (x in image columns), with
        a little background above and below as a text detector's box leaves."""
        if self.rec is None or rows[1] <= rows[0] + 2 or cols[1] <= cols[0] + 2:
            return []
        h, w = rgb.shape[:2]
        pad = max((rows[1] - rows[0]) // 4, 2)
        crop = np.empty((rows[1] - rows[0] + 2 * pad, cols[1] - cols[0], 3), dtype=np.uint8)
        crop[:, :] = np.maximum(rgb[0, 0], rgb[h - 1, w - 1])
        crop[pad : pad + rows[1] - rows[0]] = rgb[rows[0] : rows[1], cols[0] : cols[1]]
        try:
            got = self.rec.recognize_chars([crop])
            read = got.pop() if got else []
        except Exception:  # noqa: BLE001 - a crop the recogniser cannot take reads as nothing
            read = []
        return [RecChar(c.text, c.x + float(cols[0]), c.conf) for c in read]


def background(rgb: np.ndarray) -> np.ndarray:
    """The background: per channel median of the border pixels."""
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]), axis=0)
    return np.sort(border, axis=0)[border.shape[0] // 2].astype(np.uint8)


def clear_edge_fragments(rgb: np.ndarray, rec: TextRecognizer | None) -> bool:
    """Clears cut-off pieces at the edges of ``rgb`` (H x W x 3 uint8) in place; returns whether
    anything was cleared. ``rec`` reads the bands (which script, a Chinese band's pitch); without it
    every band is of unknown script and no side character is taken."""
    h, w = rgb.shape[:2]
    if h < 8 or w < 8:
        return False
    reader = Reader(rec)
    full_ink = ink_mask(rgb)
    comps = Components(full_ink)
    labels = comps.labels
    pieces = [Piece(*v) for v in zip(*(a.tolist() for a in (comps.x1, comps.y1, comps.x2 + 1, comps.y2 + 1, comps.area)))]
    bg = background(rgb)
    # tall pieces (0.45 of the height or more) can join the line above or below to the formula:
    # lines are found without them, and they are never taken
    tall = [(p.y2 - p.y1) * 100 >= 45 * h for p in pieces]
    ink, seen = full_ink.copy(), rgb.copy()
    if any(tall):
        m = np.array([False] + tall)[labels]
        ink[m] = False
        seen[m] = bg
    rows = runs(ink.any(axis=1))
    if len(rows) < 2:
        return False

    def ink_cols(band):
        cols = np.flatnonzero(ink[band[0] : band[1]].any(axis=0))
        return (int(cols[0]), int(cols[-1]) + 1) if cols.size else None

    def margins(rest) -> bool:
        """The content's own side margins: a loose capture leaves blank beside it, a tight crop not."""
        flags = np.zeros(w, dtype=bool)
        for b in rest:
            flags |= ink[b[0] : b[1]].any(axis=0)
        cols = np.flatnonzero(flags)
        return cols.size > 0 and int(cols[0]) >= 2 and int(cols[-1]) + 3 <= w

    def script_of(band, img):
        cols = ink_cols(band)
        if cols is None:
            return UNKNOWN
        read = reader.read(img, band, cols)
        cells = cjk_cells(read)
        if len(cells) * 2 >= max(len(read), 1):
            # two characters only may stand in separate cells (a matrix's words): their step is the
            # pitch only when it could be one for a whole line this high
            pitch = cjk_pitch(cells)
            if pitch is not None and (len(cells) >= 3 or pitch <= 1.3 * float(band[1] - band[0])):
                return ("chinese", cjk_grid(~ink[band[0] : band[1], cols[0] : cols[1]].any(axis=0), pitch)[0])
        body = latin_body(ink, band, cols)
        return ("latin", body) if body is not None and words(read) else UNKNOWN

    def judge(band, at_top, nxt, rest, text_only, img):
        """A band at the top (``at_top``) or bottom edge: (True = a whole enough text line, False = a
        cut line to clear, None = not a cut text line; whether it read as text)."""
        height = band[1] - band[0]
        gap = nxt[0] - band[1] if nxt[0] >= band[1] else max(band[0] - nxt[1], 0)
        cols = ink_cols(band)
        # a single blank row may part a line of text from the next, not a formula's pieces
        if nxt[1] - nxt[0] <= 3 or cols is None:
            return None, False
        if not (cols[1] - cols[0] >= 0.8 * w or margins([b for b in rest if b[0] > 1 and b[1] + 1 < h])):
            return None, False
        if height <= 3:
            return (False if gap >= 2 else None), False
        script = script_of(band, img)
        # a tall piece reaching into the band makes it part of the formula unless it reads as text
        attached = any(t and p.y1 < band[1] and p.y2 > band[0] for p, t in zip(pieces, tall))
        if (gap < 2 or text_only or attached) and script == UNKNOWN:
            return None, False
        if script[0] == "latin":
            body = script[1]
            margin = max(int(round_half_away_scalar(0.15 * float(body[1] - body[0]))), 2)
            if (body[0] if at_top else height - body[1]) >= margin:
                verdict = True
            elif at_top:  # cut at or through the mean line: a line of words has ascenders
                verdict = False
            else:
                # a line without descenders ends on its baseline, the row with the most ink; a cut
                # through the body ends on ordinary rows, its body short against the ascender zone
                body_rows = densities(ink, band, cols)[body[0] : body[1]]
                verdict = max(body_rows[-2:]) >= 1.3 * median(body_rows) and body[0] <= 0.7 * (body[1] - body[0])
        elif script[0] == "chinese":
            verdict = float(height) >= KEEP_LINE * CJK_HEIGHT * script[1]
        else:
            # strokes cross the edge: two runs of ink in the edge row, or three ink pixels
            row = ink[band[0] if at_top else band[1] - 1]
            crossing = len(runs(row)) >= 2 or int(row.sum()) >= 3
            low = float(height) < 0.8 * median(float(b[1] - b[0]) for b in rest)
            verdict = False if (low and crossing) else None
        return verdict, script != UNKNOWN

    clear_rows: list[tuple[int, int]] = []
    top, bottom = 0, len(rows)
    text_edge = False
    # lines a few pixels join to the formula: parted at rows with little ink, judged only as text
    counts = ink.sum(axis=1)
    loose = runs(counts > int(max(int(counts.max()) * 0.04, 2.0)))
    if rows[0][0] <= 1:
        v, text = judge(rows[0], True, rows[1], rows[1:], False, seen)
        text_edge |= text or v is False
        if v is False:
            clear_rows.append(rows[0])
            top = 1
        else:
            nxt = next((b for b in loose[1:] if b[1] - b[0] > 3), None)
            if nxt is not None and v is None and loose[0][0] <= 1 and loose[0][1] < rows[0][1]:
                v, _ = judge((loose[0][0], nxt[0]), True, nxt, loose[1:], True, seen)
                # only a cleared line tells of a loose capture (a formula's last row may read as words)
                text_edge |= v is False
                if v is False:
                    clear_rows.append(loose[0])
    if rows[-1][1] + 1 >= h and bottom - top > 1:
        v, text = judge(rows[-1], False, rows[-2], rows[top:-1], False, seen)
        text_edge |= text or v is False
        if v is False:
            clear_rows.append(rows[-1])
            bottom -= 1
        else:
            prev = next((b for b in reversed(loose[:-1]) if b[1] - b[0] > 3), None)
            if prev is not None and v is None and loose[-1][1] + 1 >= h and loose[-1][0] > rows[-1][0]:
                v, _ = judge((prev[1], loose[-1][1]), False, prev, loose[:-1], True, seen)
                text_edge |= v is False
                if v is False:
                    clear_rows.append(loose[-1])
    # a cleared line takes the pieces whose middle lies in it; a tall piece reaching into it stays
    clear_pieces = [
        i
        for a, b in clear_rows
        for i, p in enumerate(pieces)
        if not tall[i] and a <= (p.y1 + p.y2) // 2 < b and (p.y1 >= a or p.y2 <= b) and p.y2 - p.y1 <= 2 * (b - a)
    ]
    if text_edge:  # side characters, band by band
        for band in rows[top:bottom]:
            cleared = set(clear_pieces)
            inside = [i for i, p in enumerate(pieces) if not tall[i] and i not in cleared and p.y1 >= band[0] and p.y2 <= band[1]]
            band_ink = max(sum(pieces[i].area for i in inside), 1)
            for left in (True, False):
                edge = [i for i in inside if (pieces[i].x1 == 0 if left else pieces[i].x2 == w)]
                if edge:
                    take = side_cut(pieces, inside, edge, left, w, ink, seen, reader)
                    if sum(pieces[i].area for i in take) * 10 <= band_ink * 3:
                        clear_pieces.extend(take)
    if not clear_pieces:
        return False
    # a cleared piece takes its anti-aliased rim (blank pixels next to it) with it
    gone = np.zeros(len(pieces) + 1, dtype=bool)
    gone[np.array(clear_pieces) + 1] = True
    gone = gone[labels]
    rgb[gone | ((labels == 0) & _dilate3(gone))] = bg
    return True


def side_cut(pieces, inside, edge, left, w, ink, rgb, reader) -> list[int]:
    """The pieces of the character cut by the left (``left``) or right edge of a band that go: those
    of a character showing less than :data:`KEEP_CHAR` of its width. ``edge``: the band's pieces
    touching that edge; ``inside``: all the band's pieces."""

    def near(i: int) -> int:  # distance from the edge
        return pieces[i].x1 if left else w - pieces[i].x2

    def far(i: int) -> int:
        return pieces[i].x2 if left else w - pieces[i].x1

    def ph(i: int) -> int:
        return pieces[i].y2 - pieces[i].y1

    # the text line of the cut character: rows of the pieces near the edge overlapping it, tall ones
    # (a formula's fraction or bracket) aside
    e1, e2 = min(pieces[i].y1 for i in edge), max(pieces[i].y2 for i in edge)
    cand = [i for i in inside if near(i) < 3 * max(e2 - e1, 8) and pieces[i].y1 < e2 and pieces[i].y2 > e1]
    hm = median(float(ph(i)) for i in cand)
    local = [i for i in cand if i in edge or float(ph(i)) <= 2.0 * hm]
    y1, y2 = min(pieces[i].y1 for i in local), max(pieces[i].y2 for i in local)
    line_h = float(y2 - y1)
    reach = int(8.0 * line_h)
    local = [i for i in inside if near(i) < reach and pieces[i].y1 >= max(y1 - 1, 0) and pieces[i].y2 <= y2 + 1]
    local += [i for i in edge if i not in local]
    # the script of the characters nearest the edge (further in may be the formula)
    span = int(4.0 * line_h)
    read = reader.read(rgb, (y1, y2), (0, min(span, w)) if left else (max(w - span, 0), w))
    read = [c for c in sorted(read, key=lambda c: c.x if left else -c.x) if c.text.strip()][:4]
    cells = cjk_cells(read)
    letters = sum(1 for c in read if all(ch.isascii() and ch.isalpha() for ch in c.text))
    full = reader.read(rgb, (y1, y2), (0, min(reach, w)) if left else (max(w - reach, 0), w))
    take = list(edge)
    if cells and len(cells) * 2 >= len(read):
        # cells on the character pitch: the first boundary inside from the edge ends the cut cell
        p0 = cjk_pitch(cjk_cells(full))
        if p0 is None or not (0.8 * line_h <= p0 < 1.4 * line_h):
            p0 = line_h / CJK_HEIGHT
        col_has = ink[y1:y2].any(axis=0)
        by_d = col_has if left else col_has[::-1]  # by distance from the edge
        em, phase = cjk_grid(~by_d[: min(reach, w)], p0)
        end = phase + em if phase < 0.1 * em else phase
        take = [i for i in local if float(far(i)) <= end + 1.0 and float(near(i)) < end]
        if not take:
            return take

        def col_ink(a: float, b: float) -> float:
            return float(by_d[int(max(a, 0.0)) : int(max(min(b, float(w)), 0.0))].sum())

        # ink columns of the cut cell against those of whole cells (median)
        visible = col_ink(0.0, end)
        whole = [v for k in range(6) if end + k * em + em <= reach and (v := col_ink(end + k * em, end + k * em + em)) > 0.0]
        expected = max(median(whole), 1.0)
    elif letters >= 2 and letters * 4 >= len(read) * 3:
        while more := [i for i in local if i not in take and near(i) < max(far(j) for j in take)]:
            take.extend(more)
        visible = float(max(far(i) for i in take))
        # a letter's width: the median of the whole letters near the edge (marks and dots aside)
        expected = max(median(float(pieces[i].x2 - pieces[i].x1) for i in local if i not in take and float(ph(i)) >= 0.4 * line_h), 1.0)
    else:  # neither Chinese nor words: maybe a formula's glyph, left alone
        return []
    return [] if visible / expected >= KEEP_CHAR else take
