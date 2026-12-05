"""Formula line splitting and composition (upstream ``formula_lines.py`` and the line-result helpers of
``runtime.py``): a formula image is cut into rows and very wide rows into segments, the recognised pieces
are joined back into one LaTeX string, and :func:`read_formulas` runs the whole procedure with any
recogniser that has ``recognize_one(rgb) -> (text, score)`` and ``recognize_many(images) -> list``."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import cv2
import numpy as np

from ..latex_alignment import align_latex_relation_lines
from ._num import gray_f32, sum_seq
from .ink import row_bands
from .polarity import normalize_polarity

# (left, top, right, bottom), right and bottom exclusive, in the coordinates of the split image.
LineBox = tuple[int, int, int, int]
RecResult = tuple[str, float]
SevereFlags = Callable[[str], "set[str] | frozenset[str]"]


@dataclass(eq=False)
class FormulaLineCrop:
    """One crop to recognise: ``image`` is a copy of the polarity-normalised input inside ``bbox``."""

    image: np.ndarray
    bbox: LineBox


@dataclass(eq=False)
class FormulaLineGroup:
    """One formula row, split into one or more horizontal segments."""

    crops: list[FormulaLineCrop] = field(default_factory=list)


WIDE_LINE_ASPECT_RATIO = 7.0
VISUALTEX_SEGMENT_ASPECT = 20  # rows wider than this many times their height are cut into segments
LOW_SEGMENT_CONFIDENCE = 0.95
WHOLE_LINE_CONFIDENCE_MARGIN = 0.02
SPLIT_RECHECK_BELOW = 0.97  # a split reading scoring below this is checked against the whole image
WHOLE_READING_MARGIN = 0.01  # the whole reading wins when it scores this much higher


# --- Splitting ---


def ink_mask(rgb: np.ndarray) -> np.ndarray:
    """Upstream 0.3.4 ``_ink_mask`` (not the algorithm of :func:`.ink.ink_mask`): pixels darker than the
    background, minus a dark frame touching three corners and a thin border. Raises ``ValueError`` on an
    empty or non-RGB image and where upstream raises (a one-pixel-thin image with a dark frame)."""
    if rgb.ndim != 3 or rgb.shape[2] < 3 or 0 in rgb.shape[:2]:
        raise ValueError(f"ink mask needs a non-empty RGB image, got shape {rgb.shape}")
    h, w = rgb.shape[:2]
    gray = gray_f32(rgb)
    mask = gray < np.float32(min(max(float(np.percentile(gray, 95)) - 28.0, 80.0), 245.0))
    cs = max(min(h, w) // 30, 4)
    corners = (np.s_[:cs, :cs], np.s_[:cs, -cs:], np.s_[-cs:, :cs], np.s_[-cs:, -cs:])
    if sum(mask[c].mean() >= 0.25 for c in corners) >= 3:
        if min(h, w) == 1:
            raise ValueError(f"upstream _remove_dark_outer_frame raises IndexError on a {h}x{w} mask")
        # the 8-connected components touching a corner window
        count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S)
        seeds = np.zeros(count, dtype=bool)
        for c in corners:
            seeds[labels[c]] = True
        seeds[0] = False
        frame = seeds[labels]
        if np.count_nonzero(frame) >= max(32, round(h * w * 0.0005)):
            mask &= ~frame
    b = max(min(h, w) // 80, 1)
    mask[:b] = mask[-b:] = False
    mask[:, :b] = mask[:, -b:] = False
    return mask


def _bounds(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """``(min_y, max_y, min_x, max_x)`` of the set pixels, or None."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])


def as_rgb_array(image: np.ndarray) -> np.ndarray:
    """Upstream ``_as_rgb_array``: gray stacked to RGB, the first 3 channels kept, then polarity normalised."""
    image = np.asarray(image)
    if image.ndim == 2:
        rgb = np.repeat(image[:, :, None], 3, axis=2)
    elif image.ndim == 3 and image.shape[2] >= 3:
        rgb = np.ascontiguousarray(image[:, :, :3])
    else:
        raise ValueError(f"unsupported formula image shape: {list(image.shape)}")
    return normalize_polarity(rgb.astype(np.uint8, copy=False))


def split_formula_line_groups(image: np.ndarray) -> list[FormulaLineGroup]:
    """The rows of a formula image (:mod:`.rows`), a very wide row cut into segments (a segment loses its
    context, so only rows the recogniser cannot read whole). Empty means "read the whole image". Crops
    come from the polarity-normalised image."""
    from .rows import split_rows

    rgb = as_rgb_array(image)
    h, w = rgb.shape[:2]
    rows = split_rows(rgb)
    if not rows:
        segments = _split_wide_line_segments(FormulaLineCrop(rgb, (0, 0, w, h))) if w >= VISUALTEX_SEGMENT_ASPECT * h else []
        return [FormulaLineGroup(segments)] if len(segments) > 1 else []
    wide = [r.image.shape[1] >= VISUALTEX_SEGMENT_ASPECT * r.image.shape[0] for r in rows]
    return [FormulaLineGroup(_split_wide_line_segments(r) if x else [r]) for r, x in zip(rows, wide)]


def formula_boxes_ink_coverage(image: np.ndarray, boxes: Sequence[Sequence[Sequence[float]]]) -> float:
    """The fraction of ink pixels inside any of the boxes (each a list of points)."""
    mask = ink_mask(as_rgb_array(image))
    ink = np.count_nonzero(mask)
    if ink == 0 or len(boxes) == 0:
        return 0.0
    h, w = mask.shape
    covered = np.zeros((h, w), dtype=bool)
    for points in boxes:
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        left, top = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
        right, bottom = min(w, math.ceil(max(xs))), min(h, math.ceil(max(ys)))
        if right > left and bottom > top:
            covered[top:bottom, left:right] = True
    return np.count_nonzero(mask & covered) / ink


def _split_wide_line_segments(line: FormulaLineCrop) -> list[FormulaLineCrop]:
    """Upstream ``_split_wide_line_segments``: a very wide line cut at large whitespace gaps."""
    height, width = line.image.shape[:2]
    if width < 220 or (width / max(height, 1)) < WIDE_LINE_ASPECT_RATIO:
        return [line]
    mask = ink_mask(line.image)
    if _has_large_vertical_delimiter(mask):
        return [line]
    bands = row_bands(mask.any(axis=0))
    if len(bands) < 2:
        return [line]
    ink_rows = np.flatnonzero(mask.any(axis=1))
    ink_height = int(ink_rows[-1]) - int(ink_rows[0]) + 1
    min_gap = max(6, round(ink_height * 0.45))
    min_segment, min_remainder = max(48, ink_height * 4), max(48, ink_height * 3)
    cuts: list[int] = []
    for (_, right_a), (left_b, _) in pairwise(bands):
        gap = left_b - right_a - 1
        at = right_a + 1 + gap // 2
        far = not cuts or at - cuts[-1] >= min_segment
        if gap >= min_gap and at - bands[0][0] >= min_segment and bands[-1][1] - at >= min_remainder and far:
            cuts.append(at)
    if not cuts:
        return [line]
    pieces = [_crop_segment(line.image[:, a:b], a, *line.bbox[:2]) for a, b in zip([0, *cuts], [*cuts, width])]
    segments = [s for s in pieces if s is not None]
    return segments if len(segments) > 1 else [line]


def _has_large_vertical_delimiter(mask: np.ndarray) -> bool:
    """Tall brackets or bars mean the line must stay whole."""
    height, width = mask.shape
    b = _bounds(mask) if height >= 48 and width >= 80 else None
    if b is None or (content_height := b[1] - b[0] + 1) < height * 0.42:
        return False
    window = max(6, round(width * 0.035))
    counts = np.count_nonzero(mask, axis=0)
    tall = max(12, round(content_height * 0.42))
    interior = counts[window : width - window] if width > window * 2 else counts
    return bool(np.any(counts[:window] >= tall) or np.any(counts[-window:] >= tall)) or np.count_nonzero(interior >= tall) >= 2


def _crop_segment(segment: np.ndarray, offset_x: int, base_left: int, base_top: int) -> FormulaLineCrop | None:
    """A cut piece trimmed to its ink with a small margin."""
    b = _bounds(ink_mask(segment))
    if b is None:
        return None
    height, width = segment.shape[:2]
    y1, y2, x1, x2 = max(b[0] - 4, 0), min(height, b[1] + 5), max(b[2] - 6, 0), min(width, b[3] + 7)
    if y2 - y1 < 8 or x2 - x1 < 16:
        return None
    left = base_left + offset_x
    return FormulaLineCrop(segment[y1:y2, x1:x2].copy(), (left + x1, base_top + y1, left + x2, base_top + y2))


# --- Composition ---

_WS_RE = re.compile(r"\s*")
_BEGIN_END_RE = re.compile(r"\\(begin|end)\s*\{\s*([\w*]+)\s*\}")
_LR_RE = re.compile(r"\\(left|right)(?![A-Za-z])")
_LRM_RE = re.compile(r"\\(left|right|middle)(?![A-Za-z])(\s*)(\.\s*)?")
_ROW_BREAK_RE = re.compile(r"(?<!\\)\\\\")


def _is_escaped(t: str, i: int) -> bool:
    """An odd number of backslashes right before ``i``."""
    return (i - len(t[:i].rstrip("\\"))) % 2 == 1


def _begin_end_matches(t: str) -> list[tuple[int, int, bool, str]]:
    """``\\begin{name}`` / ``\\end{name}`` as (start, end, is_begin, name)."""
    return [(m.start(), m.end(), m[1] == "begin", m[2]) for m in _BEGIN_END_RE.finditer(t)]


def _tex_group_range(t: str, start: int) -> tuple[int, int] | None:
    """(inside start, closing brace) of the group opening at the first non-space character from ``start``."""
    start = _WS_RE.match(t, start).end()
    if t[start : start + 1] != "{":
        return None
    depth, i = 1, start + 1
    while i < len(t):
        if t[i] == "\\":
            i += 1
        elif t[i] in "{}":
            depth += 1 if t[i] == "{" else -1
            if depth == 0:
                return start + 1, i
        i += 1
    return None


def _strip_outer_group(t: str) -> str:
    """One outer brace pair removed, only when it is one group."""
    t = t.strip()
    return t[1:-1].strip() if len(t) >= 2 and _tex_group_range(t, 0) == (1, len(t) - 1) else t


def _environment_spans(t: str) -> list[tuple[int, int]]:
    """The complete environments of ``t`` (an ``aligned`` only with a row break: one row is a wrapper)."""
    stack: list[tuple[int, int, str]] = []
    spans = []
    for start, end, is_begin, name in _begin_end_matches(t):
        if is_begin:
            stack.append((start, end, name))
        elif stack and stack[-1][2] == name:
            o_start, o_end, _ = stack.pop()
            if name != "aligned" or _ROW_BREAK_RE.search(t[o_end:start]):
                spans.append((o_start, end))
    return spans


def _in_spans(spans: list[tuple[int, int]], i: int) -> bool:
    return any(a <= i < b for a, b in spans)


def _strip_formula_wrappers(line: str) -> str:
    """``\\begin``/``\\end`` outside the line's complete environments dropped (with an ``array``'s column
    spec), then one outer brace group."""
    t = line.strip()
    spans = _environment_spans(t)
    out: list[str] = []
    start = 0
    for m_start, m_end, is_begin, name in _begin_end_matches(t):
        if _in_spans(spans, m_start) or m_start < start:
            continue
        out.append(t[start:m_start])
        start = m_end
        if is_begin and name == "array" and (r := _tex_group_range(t, start)):
            start = r[1] + 1
    return _strip_outer_group("".join(out) + t[start:])


def _remove_left_right(t: str) -> str:
    t = re.sub(r"\\(?:left|right)(?![A-Za-z])\s*\.", "", t)
    return re.sub(r"\\(?:left|right)(?![A-Za-z])\s*", "", t).strip()


def _make_left_right_render_safe(t: str) -> str:
    """``\\left``/``\\right`` removed when unbalanced or when the line has a row break outside environments."""
    spans = _environment_spans(t)
    outer_break = any(not _in_spans(spans, m.start()) for m in _ROW_BREAK_RE.finditer(t))
    depth = 0
    for m in _LR_RE.finditer(t):
        depth += 1 if m[1] == "left" else -1
        if depth < 0:
            break
    if (outer_break and _LR_RE.search(t)) or depth != 0:
        return _remove_left_right(t)
    return t


def _make_tex_groups_render_safe(t: str) -> str:
    """Unmatched ``}`` dropped and unclosed ``{`` closed."""
    depth = 0
    out: list[str] = []
    for i, c in enumerate(t):
        if c in "{}" and not _is_escaped(t, i):
            if c == "}" and depth == 0:
                continue
            depth += 1 if c == "{" else -1
        out.append(c)
    return "".join(out).strip() + "}" * depth


def _make_alignment_tabs_render_safe(t: str) -> str:
    """An unescaped ``&`` outside the line's complete environments becomes ``\\quad ``."""
    if "&" not in t:
        return t
    spans = _environment_spans(t)
    tab = [c == "&" and not _is_escaped(t, i) and not _in_spans(spans, i) for i, c in enumerate(t)]
    return "".join("\\quad " if x else c for c, x in zip(t, tab)).strip()


def _skip_space_left(t: str, pos: int) -> int:
    return len(t[: pos + 1].rstrip()) - 1


def _find_matching_open_brace(t: str, close_index: int) -> int | None:
    depth = 0
    for i in range(close_index, -1, -1):
        if t[i] in "{}" and not _is_escaped(t, i):
            depth += 1 if t[i] == "}" else -1
            if depth == 0:
                return i
    return None


def _skip_script_argument_left(t: str, pos: int) -> int:
    """The position left of the script argument or base ending at ``pos`` (spaces skipped first)."""
    pos = _skip_space_left(t, pos)
    if pos < 0:
        return pos
    if t[pos] == "}" and not _is_escaped(t, pos):
        start = _find_matching_open_brace(t, pos)
        return (start if start is not None else pos) - 1
    if t[pos].isalpha():
        while pos >= 0 and t[pos].isalpha():
            pos -= 1
        return pos - 1 if pos >= 0 and t[pos] == "\\" else pos
    return pos - 1


def _find_scripted_atom_start(t: str, script_index: int) -> int | None:
    pos = _skip_space_left(t, script_index - 1)
    while pos >= 0:
        left = _skip_script_argument_left(t, pos)
        before = _skip_space_left(t, left)
        if before < 0 or t[before] not in "^_" or _is_escaped(t, before):
            return left + 1
        pos = _skip_space_left(t, before - 1)
    return None


def _atom_has_top_level_script(atom: str, script: str) -> bool:
    depth = 0
    for i, c in enumerate(atom):
        if c in "{}" and not _is_escaped(atom, i):
            depth = max(depth + (1 if c == "{" else -1), 0)
        elif depth == 0 and c == script and not _is_escaped(atom, i):
            return True
    return False


def _make_double_scripts_render_safe(t: str) -> str:
    """``x^a^b`` becomes ``{x^a}^b`` so KaTeX accepts it."""
    index = 0
    while index < len(t):
        c = t[index]
        if c in "^_" and not _is_escaped(t, index):
            start = _find_scripted_atom_start(t, index)
            if start is not None and _atom_has_top_level_script(atom := t[start:index], c):
                t = t[:start] + "{" + atom.rstrip() + "}" + t[index:]
                index += 1  # upstream advances by 2 from the old index even when rstrip shortened the atom
        index += 1
    return t


def make_compilable(text: str) -> str:
    """The reading made something LaTeX can typeset (applied once to every output): unpaired ``\\left``,
    ``\\right``, ``\\middle`` lose the command (a ``.`` delimiter goes too), surplus ``&`` in a row of a
    fixed-column environment become ``\\quad``, then the render-safe steps, and spaced units
    (``\\hspace { 2 c m }``) are closed up."""
    return _close_up_units(_render_safe(_limit_alignment_tabs(_pair_delimiters(text))))


def _pair_delimiters(t: str) -> str:
    """``\\left``, ``\\right`` and ``\\middle`` paired per brace group and alignment cell; the unpaired ones
    lose the command word."""
    envs = {m[0]: m for m in _begin_end_matches(t)}
    frames: list[list[int]] = [[]]  # the open \left positions of each brace group or environment
    drop: list[int] = []
    i, n = 0, len(t)
    while i < n:
        c = t[i]
        if (m := envs.get(i)) is not None:
            if m[2]:
                frames.append([])
            elif len(frames) > 1:
                drop += frames.pop()
            i = m[1]
            continue
        if c == "\\":
            if w := _LRM_RE.match(t, i):
                if w[1] == "left":
                    frames[-1].append(i)
                elif not frames[-1]:
                    drop.append(i)
                elif w[1] == "right":
                    frames[-1].pop()
                i = w.end()
                continue
            if t[i + 1 : i + 2] == "\\":
                drop += frames[-1]
                frames[-1] = []
            i += 2
            continue
        if c == "{":
            frames.append([])
        elif c == "}" and len(frames) > 1:
            drop += frames.pop()
        elif c == "&":
            drop += frames[-1]
            frames[-1] = []
        i += 1
    drop += [p for f in frames for p in f]
    if not drop:
        return t
    drops = set(drop)
    return _LRM_RE.sub(lambda m: m[0] if m.start() not in drops else "" if m[3] else " " if m[2] else "", t)


_ARRAY_REP_RE = re.compile(r"\*\{(\d+)\}\{([^{}]*)\}")
_COLUMN_LIMITS = {
    **dict.fromkeys(("cases", "dcases", "rcases", "split"), 1),
    "gathered": 0,
    **dict.fromkeys(("matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix", "smallmatrix"), 9),
}


def _array_columns(spec: str) -> int:
    """The number of columns an ``array`` column spec declares (``*{3}{c}`` counts three)."""
    s = _ARRAY_REP_RE.sub(lambda m: m[2] * (int(m[1]) if m[1].isascii() else 1), spec)
    s = re.sub(r"([pmbwX])\{[^{}]*\}", r"\1", re.sub(r"[@!><]\{[^{}]*\}", "", s))
    return max(sum(c in "lcrpmbX" for c in s), 1)


def _limit_alignment_tabs(t: str) -> str:
    """Surplus ``&`` in a row of an environment with a fixed number of columns become ``\\quad``."""
    ms = _begin_end_matches(t)
    by_start = {m[0]: m for m in ms}
    out = list(t)
    stack: list[tuple[int, int, bool, str]] = []
    for m in ms:
        if m[2]:
            stack.append(m)
            continue
        if not stack:
            continue
        o = stack.pop()
        body, name = o[1], o[3]
        if name in _COLUMN_LIMITS:
            limit = _COLUMN_LIMITS[name]
        elif name in ("array", "subarray") and (r := _tex_group_range(t, body)):
            body, limit = r[1] + 1, _array_columns(t[r[0] : r[1]]) - 1
        else:
            continue
        depth = nested = count = 0
        i = body
        while i < m[0]:
            if (nm := by_start.get(i)) is not None:
                nested += 1 if nm[2] else -1
                i = nm[1]
                continue
            ch = t[i]
            top = depth == 0 and nested == 0
            if ch == "\\":
                if top and t[i + 1 : i + 2] == "\\":
                    count = 0
                i += 1
            elif ch in "{}":
                depth += 1 if ch == "{" else -1
            elif ch == "&" and top:
                count += 1
                if count > limit:
                    out[i] = "\\quad "
            i += 1
    return "".join(out)


_UNITS_RE = re.compile(r"(\\[hv]space\*?\s*\{|\\\\\s*\[)([-+\d\s.]*)([a-z](?:\s*[a-z])+)(\s*[\]}])")


def _close_up_units(text: str) -> str:
    """``\\hspace { 2 c m }``, ``\\\\ [ 4 p t ]``: the spaces inside a unit closed up."""
    return _UNITS_RE.sub(lambda m: m[1] + m[2].strip() + "".join(m[3].split()) + m[4].strip(), text)


def _render_safe(t: str) -> str:
    t = _make_double_scripts_render_safe(_make_left_right_render_safe(t))
    return _make_tex_groups_render_safe(_make_alignment_tabs_render_safe(t))


def compose_formula_line(segments: Sequence[str]) -> str:
    """The segment texts of one row joined into one LaTeX line."""
    return _render_safe(" ".join(s for s in map(_strip_formula_wrappers, segments) if s).strip())


def compose_aligned_formula(lines: Sequence[str]) -> str:
    """One row as is; several rows become an ``aligned`` environment aligned at their first relation."""
    cleaned = [c for c in (_render_safe(_strip_formula_wrappers(s)) for s in lines) if c]
    if len(cleaned) <= 1:
        return cleaned[0] if cleaned else ""
    body = " \\\\\n".join(align_latex_relation_lines(cleaned))
    return f"\\begin{{aligned}}\n{body}\n\\end{{aligned}}"


# --- How line results are used ---


def _mean(scores: Sequence[float]) -> float:
    return sum_seq(map(float, scores)) / len(scores) if scores else 0.0


def prefer_formula_fallback(
    candidate: str, candidate_score: float, fallback: str, fallback_score: float, severe_flags: SevereFlags
) -> bool:
    """Whether the fallback reading is cleaner (fewer severe flags) or clearly more confident."""
    c, f = set(severe_flags(candidate)), set(severe_flags(fallback))
    if len(f) < len(c):
        return fallback_score >= candidate_score * 0.78
    return f == c and fallback_score > candidate_score + 0.04


def repair_uncertain_segmented_lines(
    rgb: np.ndarray, groups: Sequence[FormulaLineGroup], grouped: list[list[RecResult]], recognizer, severe_flags: SevereFlags
) -> list[list[RecResult]]:
    """A row split into several segments is read once more as a whole when a segment is uncertain or the
    joined row has a severe flag; the whole-row reading replaces the segments when it is cleaner or
    clearly more confident."""
    repaired = [list(g) for g in grouped]
    for index, (group, results) in enumerate(zip(groups, grouped)):
        if len(group.crops) <= 1:
            continue
        line_text = compose_formula_line([t for t, _ in results])
        low = any(s < LOW_SEGMENT_CONFIDENCE for _, s in results)
        if not low and not severe_flags(line_text):
            continue
        x1, y1 = (min(c.bbox[k] for c in group.crops) for k in (0, 1))
        x2, y2 = (max(c.bbox[k] for c in group.crops) for k in (2, 3))
        text, score = recognizer.recognize_one(rgb[y1:y2, x1:x2].copy())
        line_score = _mean([s for _, s in results])
        if prefer_formula_fallback(line_text, line_score, text, score, severe_flags) or (
            low and not severe_flags(text) and score > line_score + WHOLE_LINE_CONFIDENCE_MARGIN
        ):
            repaired[index] = [(text, score)]
    return repaired


def read_formulas(images: Sequence[np.ndarray], recognizer, severe_flags: SevereFlags) -> list[RecResult]:
    """Formula images read with one procedure (a whole capture and the page's formula boxes alike): each
    image polarity-normalised and split into rows and segments; all segments of all images read in one
    batch, in image, row, segment order (int8 results depend on the batch); then per split image:
    uncertain rows re-read whole, the rows merged, a reading with severe flags replaced by the whole image
    when that is cleaner, a reading scoring below :data:`SPLIT_RECHECK_BELOW` checked against the whole
    image."""
    prepared = [(rgb, split_formula_line_groups(rgb)) for rgb in map(normalize_polarity, images)]
    jobs = [img for rgb, gs in prepared for img in ([c.image for g in gs for c in g.crops] if gs else [rgb])]
    results = [tuple(r) for r in recognizer.recognize_many(jobs)] if jobs else []
    if len(results) != len(jobs):
        raise ValueError(f"recogniser returned {len(results)} results for {len(jobs)} jobs")
    it = iter(results)
    return [
        _finish_split_reading(rgb, gs, [[next(it) for _ in g.crops] for g in gs], recognizer, severe_flags) if gs else next(it)
        for rgb, gs in prepared
    ]


def recognize_formula_rgb(rgb: np.ndarray, recognizer, severe_flags: SevereFlags) -> RecResult:
    """One image read as one formula (:func:`read_formulas` of one image)."""
    return read_formulas([rgb], recognizer, severe_flags)[0]


def _finish_split_reading(rgb, groups, grouped, recognizer, severe_flags: SevereFlags) -> RecResult:
    """The reading of a split image from its rows' results (see :func:`read_formulas`)."""
    grouped = repair_uncertain_segmented_lines(rgb, groups, grouped, recognizer, severe_flags)
    merged_text, merged_score = _merge_rows_visualtex(grouped)
    whole: RecResult | None = None
    if severe_flags(merged_text):
        whole = tuple(recognizer.recognize_one(rgb))
        if prefer_formula_fallback(merged_text, merged_score, *whole, severe_flags):
            return whole
    if merged_score < SPLIT_RECHECK_BELOW:
        whole = whole or tuple(recognizer.recognize_one(rgb))
        if whole[1] > merged_score + WHOLE_READING_MARGIN:
            return whole
    return merged_text, merged_score


def _merge_rows_visualtex(results: Sequence[Sequence[RecResult]]) -> RecResult:
    """The rows composed into one reading (a row read as a row stack gives its rows), scored with the mean
    of all segment scores."""
    lines = [r for line in results for r in _stack_rows(compose_formula_line([t for t, _ in line]))]
    return compose_aligned_formula(lines), _mean([s for line in results for _, s in line])


def _stack_rows(text: str) -> list[str]:
    """The rows of a reading that is one row stack (``aligned``, ``gathered``, ``array``, ``split`` around
    the whole of it, or bare top-level row breaks), or the reading itself."""
    t = text.strip()
    spans = _environment_spans(t)
    outer = [(a, b) for a, b in spans if not any(a2 < a and b <= b2 for a2, b2 in spans)]
    if len(outer) == 1:
        a, b = outer[0]
        ms = _begin_end_matches(t[a:b])
        around = all(ch in "{}" or ch.isspace() for ch in t[:a] + t[b:])
        if around and ms and ms[0][2] and ms[0][3] in ("aligned", "gathered", "split", "array"):
            inner = t[a + ms[0][1] : a + ms[-1][0]]
            if ms[0][3] == "array" and (g := _tex_group_range(inner, 0)):
                inner = inner[g[1] + 1 :]
            if rows := _top_level_rows(inner):
                return rows
    rows = _top_level_rows(t)
    return rows if len(rows) > 1 else [t]


def _top_level_rows(t: str) -> list[str]:
    """The parts of ``t`` between ``\\\\`` outside braces and outside any ``\\begin..\\end``."""
    depth = envs = start = i = 0
    rows = []
    while i < len(t):
        c = t[i]
        if c in "{}":
            depth += 1 if c == "{" else -1
        elif c == "\\":
            if t.startswith("\\begin", i) or (t.startswith("\\end", i) and not t.startswith("\\endgroup", i)):
                envs += 1 if t[i + 1] == "b" else -1
                i += 6 if t[i + 1] == "b" else 4
                continue
            if depth == 0 and envs <= 0 and t[i + 1 : i + 2] == "\\":
                rows.append(t[start:i].strip())
                start = i + 2
            i += 1
        i += 1
    rows.append(t[start:].strip())
    return [r for r in rows if r]
