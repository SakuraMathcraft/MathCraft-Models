"""Recognize plain text and the prose around detected formulas."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from rapidocr.utils.process_img import get_rotate_crop_image

from .adapters.text_detector import detect_text_boxes
from .adapters.text_recognizer import (
    PositionedText,
    recognize_positioned_text,
    recognize_pp_text_lines,
)
from .formula_structure import is_small_baseline_ring
from .geometry import (
    box_to_points,
    box_to_xyxy,
    is_informative_ocr_box,
    mask_boxes,
    points_to_box,
    split_text_box_around_formulas,
)
from .image import rgb_to_bgr
from .layout import annotate_blocks, merge_blocks_text
from .providers import ProviderInfo
from .results import (
    Box4P,
    MathCraftBlock,
    MixedRecognitionResult,
    OCRRegion,
)

_HAN_LETTERS = re.compile(r"[\u3400-\u9fff]")


class TextPipeline:
    def __init__(
        self,
        detector_dir: Path,
        recognizer_dir: Path,
        provider_info: ProviderInfo,
        batch_size: int,
    ) -> None:
        self._detector_dir = detector_dir
        self._recognizer_dir = recognizer_dir
        self._provider = provider_info
        self._batch_size = batch_size

    def read_lines(
        self, crops: list[np.ndarray], *, batch_size: int | None = None
    ) -> list[tuple[str, float]]:
        return recognize_pp_text_lines(
            crops,
            self._recognizer_dir,
            self._provider,
            rec_batch_num=batch_size or self._batch_size,
        )

    def read_positioned(
        self, crops: list[np.ndarray], *, characters: bool = False
    ) -> list[PositionedText]:
        return recognize_positioned_text(
            crops,
            self._recognizer_dir,
            self._provider,
            rec_batch_num=self._batch_size,
            characters=characters,
        )

    def recognize(
        self,
        rgb: np.ndarray,
        *,
        min_text_score: float = 0.45,
    ) -> MixedRecognitionResult:
        bgr = rgb_to_bgr(rgb)
        blocks = self._recognize_boxes(bgr, self._detect_boxes(bgr), min_text_score)
        height, width = rgb.shape[:2]
        ordered_blocks = annotate_blocks(blocks, image_size=(int(width), int(height)))
        return MixedRecognitionResult(
            text=merge_blocks_text(ordered_blocks),
            regions=tuple(
                OCRRegion(block.box, block.text, block.score) for block in blocks
            ),
            blocks=ordered_blocks,
            provider=self._provider.active_provider,
        )

    def read_around_formulas(
        self,
        rgb: np.ndarray,
        formula_block_boxes: tuple[Box4P, ...],
        min_text_score: float,
    ) -> list[MathCraftBlock]:
        height, width = rgb.shape[:2]
        bgr = rgb_to_bgr(rgb)
        masked_bgr = rgb_to_bgr(
            mask_boxes(
                rgb, formula_block_boxes, margin=_formula_mask_margin(width, height)
            )
        )
        boxes = [
            segment.box
            for box in self._detect_boxes(bgr)
            for segment in split_text_box_around_formulas(box, formula_block_boxes)
            if is_informative_ocr_box(masked_bgr, segment.box)
        ]
        blocks = self._recognize_boxes(masked_bgr, boxes, min_text_score)
        if any(_HAN_LETTERS.search(block.text) for block in blocks):
            for index, block in enumerate(blocks):
                if block.text not in {"o", "O", "0"} or block.score >= 0.93:
                    continue
                left, top, right, bottom = map(round, box_to_xyxy(block.box))
                glyph = rgb[max(0, top) : bottom, max(0, left) : right]
                if is_small_baseline_ring(glyph):
                    blocks[index] = replace(block, text="。")
        return blocks

    def _detect_boxes(self, bgr: np.ndarray) -> list[Box4P]:
        points, _ = detect_text_boxes(bgr, self._detector_dir, self._provider)
        boxes = (points_to_box(polygon) for polygon in points)
        return [box for box in boxes if is_informative_ocr_box(bgr, box)]

    def _recognize_boxes(
        self, bgr: np.ndarray, boxes: list[Box4P], min_score: float
    ) -> list[MathCraftBlock]:
        if not boxes:
            return []
        crops = [get_rotate_crop_image(bgr, box_to_points(box)) for box in boxes]
        return [
            MathCraftBlock("text", box, clean, score, "text_rec")
            for box, (text, score) in zip(boxes, self.read_lines(crops), strict=True)
            if (clean := text.strip()) and score >= min_score
        ]


def _formula_mask_margin(width: int, height: int) -> int:
    return max(2, int(round(max(width, height) / 640.0)))
