"""Captures with two polarities (a dark box with light ink on a light page, a light image inside a
dark app), before anything else reads them: the global polarity rule cannot invert one part without
the other, and a box's border is read as a frame. :func:`content_region` (0.3.5's) cuts a framed
screenshot down to its canvas when the frame holds no ink; :func:`invert_dark_regions` inverts every
large uniform dark region with its letters and paints its outline as paper, when what stays is light.
"""

from __future__ import annotations

import cv2
import numpy as np

from ._num import Components, gray_f32, median_f64

DARK = np.float32(110.0)
REGION_AREA = 0.04
REGION_FILL = 0.5
REGION_SPREAD = 28.0
LETTER_AREA = 0.02
LIGHT_LEFT = 0.04
PAPER = 160
FRAME_INK = 48.0
OUTLINE = 2


def _share(values: np.ndarray, condition: np.ndarray) -> float:
    return float(np.count_nonzero(condition)) / max(values.size, 1)


def content_region(rgb: np.ndarray) -> tuple[int, int, int, int]:
    """An inset rectangular canvas bounded by a uniform screenshot frame, as (left, top, right,
    bottom); the whole image when there is none."""
    height, width = rgb.shape[:2]
    whole = (0, 0, width, height)
    if min(height, width) < 32:
        return whole
    gray = np.minimum(gray_f32(rgb) + np.float32(0.5), np.float32(255)).astype(np.uint8)
    edges = np.concatenate((gray[0], gray[height - 1], gray[:, 0], gray[:, width - 1]))
    outer = median_f64(edges)
    if _share(edges, np.abs(edges.astype(np.float64) - outer) <= 8.0) < 0.98:
        return whole
    if 70.0 < outer < 185.0:
        return whole
    center = gray[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4]
    inner = median_f64(center)
    if abs(inner - outer) < 84.0:
        return whole
    midpoint = int(np.floor(abs((inner + outer) / 2.0) + 0.5))  # f64 round, half away from zero
    mask = gray.astype(np.int32) >= midpoint if inner > outer else gray.astype(np.int32) <= midpoint
    comps = Components(mask, eight=True)
    if comps.count == 0:
        return whole
    best = int(np.argmax(comps.area))  # the largest; on ties the first
    x, y = int(comps.x1[best]), int(comps.y1[best])
    right, bottom = int(comps.x2[best]) + 1, int(comps.y2[best]) + 1
    area = int(comps.area[best])
    w, h = right - x, bottom - y
    if (
        min(x, y, width - right, height - bottom) < 4
        or not 0.24 <= (w * h) / (width * height) <= 0.88
        or w < width * 0.52
        or h < height * 0.31
        or area < 0.76 * (w * h)
    ):
        return whole
    inside = np.zeros((height, width), dtype=bool)
    inside[y:bottom, x:right] = True
    outside = gray[~inside]
    if _share(outside, np.abs(outside.astype(np.float64) - outer) <= 10.0) < 0.98:
        return whole
    # a frame is empty (ink outside the canvas keeps the whole capture); the ring next to the canvas
    # (anti-aliasing, JPEG ringing) is not counted
    ring = 3
    near = np.zeros((height, width), dtype=bool)
    near[max(0, y - ring) : bottom + ring, max(0, x - ring) : right + ring] = True
    ink = int(np.count_nonzero(~near & (np.abs(gray.astype(np.float64) - outer) > FRAME_INK)))
    if ink > max(outside.size * 0.0005, 20.0):
        return whole
    inset = min(3, max(1, min(h, w) // 28))
    cx1, cy1, cx2, cy2 = x + inset, y + inset, right - inset, bottom - inset
    if cx2 <= cx1 or cy2 <= cy1:
        return whole
    canvas = mask[cy1:cy2, cx1:cx2]
    holes = 1.0 - float(np.count_nonzero(canvas)) / canvas.size
    if not 0.004 <= holes <= 0.26:
        return whole
    if min(np.count_nonzero(side) / side.size for side in (canvas[0], canvas[-1], canvas[:, 0], canvas[:, -1])) < 0.88:
        return whole
    return cx1, cy1, cx2, cy2


def crop_to_content(rgb: np.ndarray) -> np.ndarray:
    """``rgb`` cut down to its :func:`content_region` (the array itself when there is none)."""
    h, w = rgb.shape[:2]
    left, top, right, bottom = content_region(rgb)
    if (left, top, right, bottom) == (0, 0, w, h):
        return rgb
    return np.ascontiguousarray(rgb[top:bottom, left:right])


def invert_dark_regions(rgb: np.ndarray) -> np.ndarray:
    """Every large uniform dark region of a capture with two polarities inverted with its letters,
    the band along each region's outer contour painted as paper. Returns the (possibly new) array."""
    h, w = rgb.shape[:2]
    if h < 8 or w < 8:
        return rgb
    n = h * w
    gray = (
        rgb[:, :, 0].astype(np.float32) + rgb[:, :, 1].astype(np.float32) + rgb[:, :, 2].astype(np.float32)
    ) / np.float32(3.0)
    dark = gray < DARK
    comps = Components(dark, eight=True)
    if comps.count == 0:
        return rgb
    lab = comps.labels
    g64 = gray.astype(np.float64).ravel()
    flat = lab.ravel()
    sums = np.bincount(flat, weights=g64, minlength=comps.count + 1)
    squares = np.bincount(flat, weights=g64 * g64, minlength=comps.count + 1)
    regions = []
    for i in range(comps.count):
        cid = i + 1
        area = int(comps.area[i])
        bbox = float((comps.x2[i] - comps.x1[i] + 1) * (comps.y2[i] - comps.y1[i] + 1))
        mean = sums[cid] / area
        spread = np.sqrt(max(squares[cid] / area - mean * mean, 0.0))
        if area >= REGION_AREA * n and area >= REGION_FILL * bbox and spread <= REGION_SPREAD:
            regions.append(cid)
    if not regions:
        return rgb
    is_region = np.isin(lab, np.array(regions))
    invert = is_region.copy()
    holes = Components(~is_region, eight=False)  # what lies outside the regions
    letter = np.zeros(holes.count + 1, dtype=bool)
    region_height = {cid: int(comps.y2[cid - 1] - comps.y1[cid - 1] + 1) for cid in regions}
    for i in range(holes.count):
        x1, y1, x2, y2 = holes.x1[i], holes.y1[i], holes.x2[i], holes.y2[i]
        fx, fy = int(holes.first_x[i]), int(holes.first_y[i])
        if x1 == 0 or y1 == 0 or x2 + 1 >= w or y2 + 1 >= h or fx == 0:
            continue
        r = int(lab[fy, fx - 1])
        if r not in region_height:
            continue
        if holes.area[i] < LETTER_AREA * n and (y2 - y1 + 1) < 0.5 * region_height[r]:
            letter[i + 1] = True
    invert |= letter[holes.labels]
    if np.count_nonzero(~dark & ~invert) < LIGHT_LEFT * n:
        return rgb  # the whole capture is dark: the global polarity rule handles it
    hist = np.bincount(gray[~invert].astype(np.int64), minlength=256)
    if int(np.argmax(2 * np.cumsum(hist) >= hist.sum())) < PAPER:
        return rgb  # no light paper outside the dark part (a gradient)
    out = rgb.copy()
    out[invert] = 255 - out[invert]
    # the outer contour: the regions with everything they enclose, against what the border reaches
    lab = holes.labels
    border = np.unique(np.concatenate((lab[0], lab[h - 1], lab[:, 0], lab[:, w - 1])))
    outside = np.isin(lab, border[border != 0]).astype(np.uint8)
    kernel = np.ones((2 * OUTLINE + 1, 2 * OUTLINE + 1), np.uint8)
    out[cv2.dilate(outside, kernel, borderType=cv2.BORDER_REPLICATE) != cv2.erode(outside, kernel, borderType=cv2.BORDER_REPLICATE)] = 255
    return out
