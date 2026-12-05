"""Polarity: light ink on a mostly uniform dark background is inverted (``255 - rgb``), anything
else is left alone. This is the 0.3.4 rule (``image.normalize_formula_polarity`` before 0.3.5 added
its morphology branch); the page reader's own steps (:mod:`.regions`) handle mixed polarities."""

from __future__ import annotations

import numpy as np

from ._num import median_f32


def needs_inversion(rgb: np.ndarray) -> bool:
    h, w = rgb.shape[:2]
    n = h * w
    if rgb.size == 0:
        return False
    bright = int(np.count_nonzero(np.all(rgb >= 100, axis=2)))
    if bright * 2 > n:
        return False
    channels = rgb.shape[2]
    total = rgb[:, :, 0].astype(np.float32)
    for c in range(1, channels):
        total = total + rgb[:, :, c].astype(np.float32)
    gray = total / np.float32(channels)
    background = float(median_f32(gray))
    if background >= 100.0:
        return False
    bg32 = np.float32(background)
    fg_threshold = np.float32(background + 60.0)
    bg_count = int(np.count_nonzero(np.abs(gray - bg32) <= np.float32(20)))
    fg_count = int(np.count_nonzero(gray >= fg_threshold))
    background_fraction = bg_count / n
    foreground_fraction = fg_count / n
    return background_fraction >= 0.65 and 0.003 <= foreground_fraction <= 0.30


def normalize_polarity(rgb: np.ndarray) -> np.ndarray:
    """A new array: ``255 - rgb`` when :func:`needs_inversion`, else a copy."""
    if needs_inversion(rgb):
        return (255 - rgb).astype(np.uint8)
    return rgb.copy()
