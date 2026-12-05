"""Crops: the axis-aligned shortcut gives the general warp's result, and both follow OpenCV's
warpPerspective (INTER_CUBIC, BORDER_REPLICATE) to within its rounding."""

import cv2
import numpy as np

from mathcraft_ocr.page_reader import crops


def _image():
    y, x, c = np.mgrid[0:90, 0:260, 0:3]
    return ((x * 7 + y * 13 + c * 29 + (x * y) % 17) % 256).astype(np.uint8)


def test_an_axis_aligned_crop_is_the_general_warp():
    img = _image()
    for pts, (cw, ch) in (
        ([[12.4, 7.7], [201.9, 7.7], [201.9, 61.2], [12.4, 61.2]], (189, 53)),
        ([[-3.5, -2.25], [258.6, -2.25], [258.6, 91.0], [-3.5, 91.0]], (262, 93)),
    ):
        pts = np.array(pts, np.float32)
        m = crops.get_perspective_transform(pts, np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float32))
        tilted = list(m)
        tilted[1] += 1e-11  # past the shortcut's tolerance: the general warp
        assert np.array_equal(
            crops.warp_perspective_cubic_replicate(img, m, cw, ch),
            crops.warp_perspective_cubic_replicate(img, tilted, cw, ch),
        )


def test_follows_opencv():
    img = _image()
    pts = np.array([[12.0, 8.0], [200.0, 10.0], [198.0, 60.0], [14.0, 58.0]], np.float32)
    out = crops.get_crop_image(img, pts, turn_tall=False)
    dst = np.array([[0, 0], [out.shape[1], 0], [out.shape[1], out.shape[0]], [0, out.shape[0]]], np.float32)
    ref = cv2.warpPerspective(img, cv2.getPerspectiveTransform(pts, dst), (out.shape[1], out.shape[0]),
                              flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    assert np.abs(out.astype(int) - ref.astype(int)).max() <= 3
    assert np.mean(out == ref) > 0.99


def test_tall_crops_turn_only_when_asked():
    img = _image()
    pts = np.array([[10, 5], [30, 5], [30, 80], [10, 80]], np.float32)
    assert crops.get_crop_image(img, pts, turn_tall=True).shape[:2] == (20, 75)
    assert crops.get_crop_image(img, pts, turn_tall=False).shape[:2] == (75, 20)
