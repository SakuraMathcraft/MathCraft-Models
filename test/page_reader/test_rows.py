"""Tests of :mod:`mathcraft_ocr.page_reader.rows` (the Rust module has no unit tests of its own:
these check its rules on synthetic formulas and the vectorised row images against a pixel-by-pixel
transcription of the reference loop)."""

import numpy as np

from mathcraft_ocr.page_reader import rows
from mathcraft_ocr.page_reader.formula_lines import split_formula_line_groups


def _glyphs(img, y, x0, n, gw=10, gh=14, step=16):
    for k in range(n):
        x = x0 + k * step
        img[y : y + gh, x : x + gw] = 0


def test_two_lines_become_two_rows():
    img = np.full((80, 220, 3), 255, dtype=np.uint8)
    _glyphs(img, 10, 10, 12)
    _glyphs(img, 50, 30, 8)
    out = rows.split_rows(img)
    assert [c.bbox for c in out] == [(6, 6, 200, 28), (26, 46, 156, 68)]
    assert out[0].image.shape == (22, 194, 3)
    groups = split_formula_line_groups(img)
    assert [[c.bbox for c in g.crops] for g in groups] == [[(6, 6, 200, 28)], [(26, 46, 156, 68)]]


def test_fraction_stays_one_row():
    img = np.full((80, 220, 3), 255, dtype=np.uint8)
    _glyphs(img, 10, 60, 4)  # numerator
    img[33:35, 50:130] = 0  # fraction bar
    _glyphs(img, 42, 60, 4)  # denominator
    _glyphs(img, 26, 140, 3)  # the rest of the line, level with the bar
    assert rows.split_rows(img) == []


def test_small_image_or_one_line():
    assert rows.split_rows(np.full((15, 200, 3), 255, dtype=np.uint8)) == []
    img = np.full((40, 220, 3), 255, dtype=np.uint8)
    _glyphs(img, 12, 10, 12)
    assert rows.split_rows(img) == []


def _literal_row_image(rgb, labels, piece_row, r, bbox):
    h, w = labels.shape
    x1, y1, x2, y2 = bbox
    img = np.full((y2 - y1, x2 - x1, 3), 255, np.uint8)

    def own(py, px):
        lab = labels[py, px]
        return lab != 0 and piece_row[lab] == r

    for yy in range(y1, y2):
        for xx in range(x1, x2):
            if labels[yy, xx] != 0:
                keep = own(yy, xx)
            else:
                ys = range(max(0, yy - 1), min(yy + 2, h))
                xs = range(max(0, xx - 1), min(xx + 2, w))
                near_own = any(own(a, b) for a in ys for b in xs)
                near_other = any(labels[a, b] != 0 and not own(a, b) for a in ys for b in xs)
                keep = near_own or not near_other
            if keep:
                img[yy - y1, xx - x1] = rgb[yy, xx, :3]
    return img


def test_row_image_matches_pixel_loop():
    rng = np.random.default_rng(3)
    for _ in range(20):
        h, w = rng.integers(5, 40, size=2)
        rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        labels = np.where(rng.random((h, w)) < 0.4, rng.integers(1, 6, size=(h, w)), 0).astype(np.int32)
        piece_row = np.array([-1] + list(rng.integers(-1, 3, size=5)), dtype=np.int64)
        row_map = piece_row[labels]
        for r in range(3):
            y1, y2 = sorted(rng.integers(0, h + 1, size=2))
            x1, x2 = sorted(rng.integers(0, w + 1, size=2))
            bbox = (int(x1), int(y1), int(x2), int(y2))
            got = rows._row_image(rgb, row_map, labels != 0, r, bbox)
            assert np.array_equal(got, _literal_row_image(rgb, labels, piece_row, r, bbox))
