"""One image-preparation stage before anything reads a capture, and one definition of ink for every
step that looks at pixels (Chinese runs, edge fragments, display extension).

1. Polarity: a dark-mode capture is turned light.
2. Background: uneven light, shade and tinted paper are divided out (:mod:`.flatten`), faint ink
   stretched to black.
3. Ruled lines: the faint lines of squared or ruled paper (rows or columns light grey across the
   whole capture, repeated) are painted with the paper; ink crossing them stays.
4. Ink (:func:`ink`): a pixel is ink when its grey level is below 200/255 of the paper around it.
"""

from __future__ import annotations

import numpy as np

from ._num import gray_f64, image_mean
from .flatten import Paper, flatten_background
from .polarity import normalize_polarity


def prepare(rgb: np.ndarray) -> np.ndarray:
    """Steps 1 to 3; returns a new array."""
    out = normalize_polarity(rgb)
    out = flatten_background(out)
    return remove_ruled_lines(out)


def _line_flags(gray: np.ndarray) -> list[int]:
    """Indices of the rows of ``gray`` (n x len) that are ruled lines (see the module doc)."""
    n, length = gray.shape
    marked_mask = gray < 245.0
    marked = marked_mask.sum(axis=1)
    faint = (marked_mask & (gray >= 140.0)).sum(axis=1)
    full = marked * 10 >= length * 9
    flags = full & (faint * 2 >= marked)
    dark = full & (faint * 2 < marked)
    # the light rim beside a dark full-length stroke (a determinant's bar) is not a ruled line
    near_dark = np.zeros(n, dtype=bool)
    near_dark[1:] |= dark[:-1]
    near_dark[:-1] |= dark[1:]
    flags = flags & ~near_dark
    out: list[int] = []
    runs = 0
    i = 0
    while i < n:
        if flags[i]:
            start = i
            while i < n and flags[i]:
                i += 1
            if i - start <= 3:
                out.extend(range(start, i))
                runs += 1
        else:
            i += 1
    return out if runs >= 2 else []


def remove_ruled_lines(rgb: np.ndarray) -> np.ndarray:
    """Step 3 (the array itself when nothing is painted)."""
    h, w = rgb.shape[:2]
    if h < 8 or w < 8:
        return rgb
    if image_mean(rgb) < 128.0:
        return rgb
    gray = gray_f64(rgb)
    rows = _line_flags(gray)
    cols = _line_flags(gray.T)
    if not rows and not cols:
        return rgb
    out = rgb.copy()
    faint = gray >= 140.0
    for y in rows:
        out[y, faint[y]] = 255
    for x in cols:
        out[faint[:, x], x] = 255
    return out


def ink(rgb: np.ndarray) -> np.ndarray:
    """Step 4: the ink pixels of ``rgb`` (a dark image is read inverted)."""
    h, w = rgb.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=bool)
    gray = gray_f64(rgb)
    if float(gray.sum()) / (h * w) < 128.0:
        gray = 255.0 - gray
    g8 = np.clip(_round_away(gray), 0, 255).astype(np.uint8)
    paper = Paper.of(g8)
    if paper is None:
        return gray * 255.0 < 200.0 * 255.0
    p = paper.levels(h, w).astype(np.float64)
    return gray * 255.0 < 200.0 * p


def _round_away(x: np.ndarray) -> np.ndarray:
    floor = np.floor(x)
    return floor + ((x - floor) >= 0.5)
