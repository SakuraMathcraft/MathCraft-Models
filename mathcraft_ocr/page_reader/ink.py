"""Foreground (ink) masks and projection bands, as 0.3.5's :mod:`mathcraft_ocr.ink` defines them,
with linear percentiles computed as ``v[lo] + (v[hi] - v[lo]) * t``."""

from __future__ import annotations

import cv2
import numpy as np

from ._num import Components, gray_f32, percentile_linear


def ink_mask(rgb: np.ndarray) -> np.ndarray:
    """``True`` where a pixel is ink."""
    h, w = rgb.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=bool)
    gray = gray_f32(rgb)
    samples = gray[::3, ::3]
    background = percentile_linear(gray, 95.0)
    if percentile_linear(samples, 45.0) < background - 22.0:
        side = max(9, min(33, min(h, w) // 5 | 1))
        kernel = np.ones((side, side), np.uint8)
        local = cv2.erode(cv2.dilate(gray, kernel), kernel)
        mask = local - gray > np.maximum(np.float32(10), local * (np.float32(28.0) / np.float32(255.0)))
    else:
        threshold = np.float32(min(max(background - 28.0, 80.0), 245.0))
        mask = gray < threshold
    cs = max(4, min(h, w) // 30)
    ch, cw = min(cs, h), min(cs, w)
    corners = (
        mask[:ch, :cw],
        mask[:ch, w - cw :],
        mask[h - ch :, :cw],
        mask[h - ch :, w - cw :],
    )
    dark = sum(1 for c in corners if c.size and np.count_nonzero(c) / c.size >= 0.25)
    if dark >= 3:
        mask = _exclude_perimeter_components(mask)
    border = max(1, min(h, w) // 80)
    mask[:border, :] = False
    mask[h - border :, :] = False
    mask[:, :border] = False
    mask[:, w - border :] = False
    return mask


def _exclude_perimeter_components(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    labels = Components(mask, eight=True).labels
    ey, ex = max(1, h // 5), max(1, w // 5)
    edge = np.unique(np.concatenate((labels[0], labels[h - 1], labels[:, 0], labels[:, w - 1])))
    interior = np.unique(labels[ey : max(ey, h - ey), ex : max(ex, w - ex)])
    drop = np.setdiff1d(edge, interior)
    drop = drop[drop != 0]
    return mask & ~np.isin(labels, drop)


def row_bands(has_ink) -> list[tuple[int, int]]:
    """Runs of ``True`` as inclusive (start, end) pairs."""
    bands: list[tuple[int, int]] = []
    start = None
    values = list(has_ink)
    for i, v in enumerate(values):
        if v and start is None:
            start = i
        elif not v and start is not None:
            bands.append((start, i - 1))
            start = None
    if start is not None:
        bands.append((start, len(values) - 1))
    return bands
