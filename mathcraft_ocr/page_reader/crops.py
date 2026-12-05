"""Quadrilateral crops as rapidocr's ``get_rotate_crop_image`` makes them, the turn of tall crops
optional (a lone fraction is taller than wide). OpenCV's ``getPerspectiveTransform`` and
``warpPerspective(INTER_CUBIC, BORDER_REPLICATE)`` are computed step by step (LU solve, 3x3 inverse,
1/32-pixel source positions, the 15-bit bicubic table) so every crop has one defined result:
``cv2.warpPerspective`` differs by a few grey levels on some pixels, which changes int8 readings of a
whole batch. For an axis-aligned box each column's source x and each row's source y is computed once.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

INTER_BITS = 5
TAB = 1 << INTER_BITS
COEF_BITS = 15


def _norm(a, b) -> np.float32:
    dx, dy = np.float32(a[0] - b[0]), np.float32(a[1] - b[1])
    return np.float32(np.sqrt(np.float32(dx * dx + dy * dy)))


def get_perspective_transform(src: np.ndarray, dst: np.ndarray) -> list[float]:
    """The 3x3 matrix (row-major) mapping the four float32 ``src`` points onto ``dst``: OpenCV's LU
    solve with partial pivoting (the ``-x*u`` products in float32)."""
    a = [[0.0] * 8 for _ in range(8)]
    b = [0.0] * 8
    for i in range(4):
        sx, sy, dx, dy = (np.float32(v) for v in (src[i][0], src[i][1], dst[i][0], dst[i][1]))
        a[i][:3] = [float(sx), float(sy), 1.0]
        a[i + 4][3:6] = [float(sx), float(sy), 1.0]
        a[i][6:] = [float(np.float32(-sx * dx)), float(np.float32(-sy * dx))]
        a[i + 4][6:] = [float(np.float32(-sx * dy)), float(np.float32(-sy * dy))]
        b[i], b[i + 4] = float(dx), float(dy)
    a0, b0 = [row[:] for row in a], b[:]
    for i in range(8):
        k = max(range(i, 8), key=lambda j: (abs(a[j][i]), -j))
        if abs(a[k][i]) < np.finfo(np.float64).eps * 100.0:
            raise ValueError("getPerspectiveTransform: singular system")
        a[i], a[k], b[i], b[k] = a[k], a[i], b[k], b[i]
        d = -1.0 / a[i][i]
        for j in range(i + 1, 8):
            alpha = a[j][i] * d
            for kk in range(i + 1, 8):
                a[j][kk] += alpha * a[i][kk]
            b[j] += alpha * b[i]
    for i in range(7, -1, -1):
        s = b[i]
        for kk in range(i + 1, 8):
            s -= a[i][kk] * b[kk]
        b[i] = s / a[i][i]
    residual = 0.0
    for i in range(8):
        s = 0.0
        for j in range(8):
            s += a0[i][j] * b[j]
        residual += (s - b0[i]) * (s - b0[i])
    if residual**0.5 >= 1e-8:
        raise ValueError("getPerspectiveTransform: residual >= 1e-8")
    return [*b, 1.0]


def _invert3(m: list[float]) -> list[float]:
    (a, b, c), (d, e, f), (g, h, i) = m[0:3], m[3:6], m[6:9]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if det == 0.0:
        return [0.0] * 9
    r = 1.0 / det
    return [(e * i - f * h) * r, (c * h - b * i) * r, (b * f - c * e) * r,
            (f * g - d * i) * r, (a * i - c * g) * r, (c * d - a * f) * r,
            (d * h - e * g) * r, (b * g - a * h) * r, (a * e - b * d) * r]


@lru_cache(maxsize=1)
def _bicubic_tab() -> np.ndarray:
    """OpenCV's ``initInterTab2D(INTER_CUBIC, fixpt=true)``: (1024, 16) int64 kernels."""
    A, one = np.float32(-0.75), np.float32(1.0)

    def cubic(x):
        c0 = ((A * (x + one) - np.float32(5.0) * A) * (x + one) + np.float32(8.0) * A) * (x + one) - np.float32(4.0) * A
        c1 = ((A + np.float32(2.0)) * x - (A + np.float32(3.0))) * x * x + one
        c2 = ((A + np.float32(2.0)) * (one - x) - (A + np.float32(3.0))) * (one - x) * (one - x) + one
        return [c0, c1, c2, one - c0 - c1 - c2]

    tab1 = [cubic(np.float32(i) * (one / np.float32(TAB))) for i in range(TAB)]
    tab = np.zeros((TAB * TAB, 16), dtype=np.int64)
    for i in range(TAB):
        for j in range(TAB):
            t = [max(-32768, min(32767, int(np.rint(np.float32(np.float32(tab1[i][k1] * tab1[j][k2]) * np.float32(1 << COEF_BITS))))))
                 for k1 in range(4) for k2 in range(4)]
            diff = sum(t) - (1 << COEF_BITS)
            if diff:
                small = big = 10  # index 2*4+2: the four central taps are searched for the extremes
                for k in (10, 11, 14, 15):
                    if t[k] < t[small]:
                        small = k
                    elif t[k] > t[big]:
                        big = k
                t[big if diff < 0 else small] -= diff
            tab[i * TAB + j] = t
    return tab


def _fixed(values) -> np.ndarray:
    """Positions already scaled to 1/32 pixel, rounded half to even (clamped to int32)."""
    return np.rint(np.clip(values, -2147483648.0, 2147483647.0)).astype(np.int64)


def _source(fixed: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """The four source indices (replicated border) and the fractional index of each position."""
    start = np.clip(fixed >> INTER_BITS, -32768, 32767) - 1
    return np.clip(start[..., None] + np.arange(4), 0, size - 1), fixed & (TAB - 1)


def _blocks(out_w: int, out_h: int):
    """(start, width) of the column blocks of OpenCV's warp loop."""
    bw = min(32 * 32 // min(16, out_h), out_w)
    return [(xb, min(bw, out_w - xb)) for xb in range(0, out_w, bw)]


def warp_perspective_cubic_replicate(src: np.ndarray, m: list[float], out_w: int, out_h: int) -> np.ndarray:
    if src.shape[0] == 0 or src.shape[1] == 0 or out_w == 0 or out_h == 0:
        raise ValueError(f"warpPerspective of {src.shape[:2]} to {out_w}x{out_h}")
    src = np.ascontiguousarray(src if src.ndim == 3 else src[:, :, None])
    in_h, in_w = src.shape[:2]
    mi = _invert3(m)
    if all(abs(v) < 1e-12 for v in (mi[1], mi[3], mi[6], mi[7])):
        w = TAB / mi[8] if mi[8] != 0.0 else 0.0
        xi = np.concatenate([_fixed((mi[0] * xb + mi[2] + mi[0] * np.arange(n, dtype=np.float64)) * w) for xb, n in _blocks(out_w, out_h)])
        yi = _fixed((mi[4] * np.arange(out_h, dtype=np.float64) + mi[5]) * w)
        (xs, xf), (ys, yf) = _source(xi, in_w), _source(yi, in_h)
        xs, ys = np.broadcast_to(xs[None], (out_h, out_w, 4)), np.broadcast_to(ys[:, None], (out_h, out_w, 4))
        weights = _bicubic_tab()[yf[:, None] * TAB + xf[None, :]]
    else:
        xi = np.empty((out_h, out_w), dtype=np.int64)
        yi = np.empty((out_h, out_w), dtype=np.int64)
        y = np.arange(out_h, dtype=np.float64)[:, None]
        for xb, n in _blocks(out_w, out_h):
            x1 = np.arange(n, dtype=np.float64)[None, :]
            ww = mi[6] * xb + mi[7] * y + mi[8] + mi[6] * x1
            ww = np.where(ww != 0.0, TAB / np.where(ww != 0.0, ww, 1.0), 0.0)
            xi[:, xb : xb + n] = _fixed((mi[0] * xb + mi[1] * y + mi[2] + mi[0] * x1) * ww)
            yi[:, xb : xb + n] = _fixed((mi[3] * xb + mi[4] * y + mi[5] + mi[3] * x1) * ww)
        (xs, xf), (ys, yf) = _source(xi, in_w), _source(yi, in_h)
        weights = _bicubic_tab()[yf * TAB + xf]
    acc = np.zeros((out_h, out_w, src.shape[2]), dtype=np.int64)
    for i in range(4):
        for j in range(4):
            acc += src[ys[..., i], xs[..., j]].astype(np.int64) * weights[..., i * 4 + j, None]
    return np.clip((acc + (1 << (COEF_BITS - 1))) >> COEF_BITS, 0, 255).astype(np.uint8)


def get_crop_image(img: np.ndarray, points, turn_tall: bool = True) -> np.ndarray:
    """The quad ``points`` (TL, TR, BR, BL) warped onto an upright crop; tall crops turned when
    ``turn_tall``. Raises ``ValueError`` for a degenerate box."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    cw = int(max(_norm(pts[0], pts[1]), _norm(pts[2], pts[3])))
    ch = int(max(_norm(pts[0], pts[3]), _norm(pts[1], pts[2])))
    if cw <= 0 or ch <= 0:
        raise ValueError(f"degenerate crop {cw}x{ch}")
    m = get_perspective_transform(pts, np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32))
    out = warp_perspective_cubic_replicate(img, m, cw, ch)
    return np.ascontiguousarray(np.rot90(out) if turn_tall and ch / cw >= 1.5 else out)
