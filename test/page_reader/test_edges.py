"""The edge step's helpers and the captures it must leave alone."""

import numpy as np

from mathcraft_ocr.page_reader import edges
from mathcraft_ocr.page_reader.cjk import bands


def test_bands_close_gaps():
    flags = [False, True, True, False, True, False, False, True]
    assert bands(flags, 1) == [(1, 3), (4, 5), (7, 8)]
    assert bands(flags, 2) == [(1, 5), (7, 8)]
    assert bands(flags, 3) == [(1, 8)]


def test_small_or_blank_images_untouched():
    img = np.full((7, 40, 3), 255, np.uint8)
    assert not edges.clear_edge_fragments(img, None)
    img = np.full((40, 40, 3), 255, np.uint8)
    assert not edges.clear_edge_fragments(img, None)
