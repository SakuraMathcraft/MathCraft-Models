"""Uneven light and coloured paper divided out of a capture (OCRopus ``nlbin``'s flattening): the
paper's colour per channel is the 80th percentile of a 48 px window (16 px blocks and their
neighbours), interpolated between block centres. Only for light paper that changes smoothly."""

from __future__ import annotations

import numpy as np

from ._num import gray_f32, image_mean, round_half_away_pos

BLOCK = 16
MAX_STEP = 30
STRETCH_FROM = 40


class Paper:
    """The paper level of one uint8 channel per 16 px block (the 80th percentile of the block and its
    neighbours), read between block centres bilinearly."""

    def __init__(self, blocks: np.ndarray) -> None:
        self.blocks = blocks
        self.bh, self.bw = blocks.shape

    @classmethod
    def of(cls, channel: np.ndarray) -> Paper | None:
        h, w = channel.shape
        if h < 2 * BLOCK or w < 2 * BLOCK:
            return None
        bh, bw = -(-h // BLOCK), -(-w // BLOCK)
        index = ((np.arange(h)[:, None] // BLOCK) * bw + np.arange(w)[None, :] // BLOCK) * 256 + channel
        hist = np.bincount(index.ravel(), minlength=bh * bw * 256).reshape(bh, bw, 256)
        padded = np.pad(hist, ((1, 1), (1, 1), (0, 0)))
        window = sum(padded[dy : dy + bh, dx : dx + bw] for dy in range(3) for dx in range(3))
        reached = np.cumsum(window, axis=2).astype(np.float64) >= 0.8 * window.sum(axis=2, keepdims=True)
        return cls(np.where(reached.any(axis=2), np.argmax(reached, axis=2), 255).astype(np.uint8))

    def white(self) -> bool:
        return bool(np.all(self.blocks == 255))

    def levels(self, h: int, w: int) -> np.ndarray:
        """The paper level at every pixel (float32)."""
        b = self.blocks.astype(np.float32)

        def axis(n: int, size: int):
            f = np.maximum((np.arange(n, dtype=np.float32) + np.float32(0.5)) / np.float32(BLOCK) - np.float32(0.5), np.float32(0))
            i0 = np.floor(f).astype(np.int64)
            return np.minimum(i0, size - 1), np.minimum(i0 + 1, size - 1), (f - np.floor(f)).astype(np.float32)

        y0, y1, ty = axis(h, self.bh)
        x0, x1, tx = axis(w, self.bw)
        one, tx, ty = np.float32(1.0), tx[None, :], ty[:, None]
        top = b[y0[:, None], x0[None, :]] * (one - tx) + b[y0[:, None], x1[None, :]] * tx
        bottom = b[y1[:, None], x0[None, :]] * (one - tx) + b[y1[:, None], x1[None, :]] * tx
        return top * (one - ty) + bottom * ty

    def smooth(self) -> bool:
        """No step between neighbouring blocks above :data:`MAX_STEP` (light and shade, not a
        coloured area with edges)."""
        v = self.blocks.astype(np.int32)
        steps = [np.abs(np.diff(v, axis=1)), np.abs(np.diff(v, axis=0))]
        return all(s.size == 0 or s.max() <= MAX_STEP for s in steps)


def flatten_background(rgb: np.ndarray) -> np.ndarray:
    """``rgb`` with its paper divided out and faint ink stretched (the array itself when unchanged)."""
    h, w = rgb.shape[:2]
    if image_mean(rgb) < 128.0:
        return rgb
    maps = [Paper.of(rgb[:, :, k]) for k in range(3)]
    if any(p is None for p in maps) or not all(p.smooth() for p in maps):
        return rgb
    out = rgb.copy()
    for k, paper in enumerate(maps):
        if not paper.white():
            bg = paper.levels(h, w)
            divided = round_half_away_pos(out[:, :, k].astype(np.float32) * np.float32(255.0) / np.maximum(bg, np.float32(1.0)))
            out[:, :, k] = np.where(bg < np.float32(254.5), np.minimum(divided, np.float32(255.0)).astype(np.uint8), out[:, :, k])
    if np.array_equal(out, rgb):
        return rgb
    # the darkest 1 % of the pixels is taken down to black
    hist = np.bincount(np.minimum(gray_f32(out).astype(np.int64), 255).ravel(), minlength=256)
    lo = int(np.argmax(np.cumsum(hist) * 100 >= h * w))
    if STRETCH_FROM <= lo < 200:
        lo32 = np.float32(lo)
        stretched = (out.astype(np.float32) - lo32) * np.float32(255.0) / (np.float32(255.0) - lo32)
        out = round_half_away_pos(np.maximum(stretched, np.float32(0.0))).astype(np.uint8)
    return out
