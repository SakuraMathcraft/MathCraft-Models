"""Numeric helpers with exactly defined results: rounding half away from zero, percentiles,
medians and connected components labelled in a defined order."""

from __future__ import annotations

import math

import cv2
import numpy as np


def round_half_away_pos(x):
    """Round non-negative values half up (numpy rounds half to even), in their own dtype."""
    floor = np.floor(x)
    return floor + ((x - floor) >= 0.5)


def round_half_away_scalar(x: float) -> float:
    """Round half away from zero."""
    if x < 0:
        return -round_half_away_scalar(-x)
    floor = math.floor(x)
    return float(floor + 1) if x - floor >= 0.5 else float(floor)


def percentile_linear(values, q: float) -> float:
    """Linear percentile on sorted values, ``v[lo] + (v[hi] - v[lo]) * t`` in float64."""
    v = np.sort(np.asarray(values).ravel())
    n = v.size
    if n == 0:
        return 0.0
    idx = (n - 1) * q / 100.0
    lo = int(np.floor(idx))
    hi = min(lo + 1, n - 1)
    t = idx - lo
    a, b = float(v[lo]), float(v[hi])
    return a + (b - a) * t


def median_f32(values) -> np.float32:
    """Median of float32 data: the middle element, or the float32 mean of the two middle ones."""
    v = np.sort(np.asarray(values, dtype=np.float32).ravel())
    n = v.size
    if n % 2 == 1:
        return v[n // 2]
    return np.float32((v[n // 2 - 1] + v[n // 2]) / np.float32(2))


def median_f64(values) -> float:
    v = np.sort(np.asarray(values).ravel())
    n = v.size
    if n % 2 == 1:
        return float(v[n // 2])
    return (float(v[n // 2 - 1]) + float(v[n // 2])) / 2.0


class Components:
    """Connected components of a mask, labelled 1.. in raster order of their first pixel.

    ``labels`` is an int32 array (0 = background); per component (index ``id - 1``): ``x1, y1, x2,
    y2`` (inclusive bounding box), ``area`` and the first pixel ``first_x, first_y`` (raster order).
    """

    def __init__(self, mask: np.ndarray, *, eight: bool = True) -> None:
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        w = mask.shape[1]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8 if eight else 4, ltype=cv2.CV_32S
        )
        n = count - 1
        if n > 0:
            flat = labels.ravel()
            uniq, first = np.unique(flat, return_index=True)
            # uniq[0] is the background (0) when any pixel is unset
            keep = uniq != 0
            uniq, first = uniq[keep], first[keep]
            order = np.argsort(first, kind="stable")
            old = uniq[order]
            remap = np.zeros(count, dtype=np.int32)
            remap[old] = np.arange(1, n + 1, dtype=np.int32)
            labels = remap[labels]
            stats = stats[old]
            first = first[order]
        else:
            first = np.zeros(0, dtype=np.int64)
            stats = stats[1:]
        self.labels = labels
        self.count = n
        self.x1 = stats[:, cv2.CC_STAT_LEFT].astype(np.int64)
        self.y1 = stats[:, cv2.CC_STAT_TOP].astype(np.int64)
        self.x2 = self.x1 + stats[:, cv2.CC_STAT_WIDTH].astype(np.int64) - 1
        self.y2 = self.y1 + stats[:, cv2.CC_STAT_HEIGHT].astype(np.int64) - 1
        self.area = stats[:, cv2.CC_STAT_AREA].astype(np.int64)
        self.first_y = (first // w).astype(np.int64) if w else first
        self.first_x = (first % w).astype(np.int64) if w else first


def gray_f32(rgb: np.ndarray) -> np.ndarray:
    """``0.299 R + 0.587 G + 0.114 B`` in float32, summed left to right."""
    r, g, b = (rgb[:, :, k].astype(np.float32) for k in range(3))
    return np.float32(0.299) * r + np.float32(0.587) * g + np.float32(0.114) * b


def gray_f64(rgb: np.ndarray) -> np.ndarray:
    """``0.299 R + 0.587 G + 0.114 B`` in float64, summed left to right."""
    r, g, b = (rgb[:, :, k].astype(np.float64) for k in range(3))
    return 0.299 * r + 0.587 * g + 0.114 * b


def image_mean(rgb: np.ndarray) -> float:
    """Mean of every byte, summed in order in float64."""
    if rgb.size == 0:
        return 0.0
    return float(np.sum(rgb, dtype=np.float64)) / rgb.size


def sum_seq(values) -> float:
    """Left-to-right float64 sum; Python 3.12's built-in ``sum``
    compensates floats and numpy's sum is pairwise, both can differ in the last bit."""
    acc = 0.0
    for v in values:
        acc += v
    return acc
