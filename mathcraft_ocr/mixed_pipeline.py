"""Recognize mixed pages by combining formula regions and a text source."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from rapidocr.utils.process_img import get_rotate_crop_image

from .adapters.formula_detector import FormulaBox, detect_formula_boxes
from .equation_numbers import (
    bind_equation_numbers,
    split_equation_number,
    with_equation_number,
)
from .formula_latex import (
    atomic_formula_script,
    case_prefix,
    formula_relations,
    has_formula_annotation,
    has_formula_fraction,
)
from .formula_lines import formula_boxes_ink_coverage
from .formula_pipeline import FormulaPipeline
from .formula_structure import single_formula_line
from .geometry import (
    box_area,
    box_to_points,
    box_to_xyxy,
    full_image_box,
    is_informative_ocr_box,
    overlap_ratio,
    xyxy_to_box,
)
from .image import (
    ImageInput,
    content_region,
    load_image_rgb,
    normalize_formula_polarity,
)
from .latex_quality import latex_quality_flags
from .layout import annotate_blocks, merge_blocks_text, resolve_formula_text_conflicts
from .mixed_boundaries import MixedBoundaries
from .mixed_structure import MixedStructures
from .pdf_text import has_native_columns, merge_pdf_structure, native_text_blocks
from .protocol import PdfTextLine
from .providers import ProviderInfo
from .results import Box4P, MathCraftBlock, MixedRecognitionResult, OCRRegion
from .text_pipeline import TextPipeline

if TYPE_CHECKING:
    import numpy as np
_FORMULA_DOMINANT_MIN_INK_COVERAGE = 0.95


class MixedPipeline:
    def __init__(
        self,
        detector_dir: Path,
        provider_info: ProviderInfo,
        formula: FormulaPipeline,
        text: TextPipeline,
    ) -> None:
        self._detector_dir = detector_dir
        self._provider = provider_info
        self.formula = formula
        self.text = text
        self.structures = MixedStructures(formula, text)
        self.boundaries = MixedBoundaries(formula, text)

    def recognize(
        self,
        image: ImageInput,
        *,
        min_text_score: float,
        pdf_text_lines: list[PdfTextLine] | None,
    ) -> MixedRecognitionResult:
        rgb = load_image_rgb(image)
        height, width = rgb.shape[:2]
        bounds = (0, 0, width, height) if pdf_text_lines else content_region(rgb)
        left, top, right, bottom = bounds
        result = self._recognize_rgb(
            normalize_formula_polarity(rgb[top:bottom, left:right]),
            min_text_score,
            pdf_text_lines,
        )
        if bounds == (0, 0, width, height):
            return result
        return replace(
            result,
            blocks=tuple(
                replace(
                    block,
                    box=_offset_box(block.box, left, top),
                    image_size=(width, height),
                )
                for block in result.blocks
            ),
            regions=tuple(
                replace(region, box=_offset_box(region.box, left, top))
                for region in result.regions
            ),
        )

    def _recognize_rgb(
        self,
        rgb: np.ndarray,
        min_text_score: float,
        pdf_text_lines: list[PdfTextLine] | None,
    ) -> MixedRecognitionResult:
        boxes = tuple(
            box
            for box in detect_formula_boxes(rgb, self._detector_dir, self._provider)
            if is_informative_ocr_box(
                rgb,
                box.box,
                min_width=4.0,
                min_height=4.0,
                min_area=24.0,
                blank_mean_threshold=252.0,
                blank_std_threshold=3.0,
            )
        )
        height, width = rgb.shape[:2]
        image_size = int(width), int(height)
        decoded = None
        if pdf_text_lines:
            decoded = self._decode_regions(rgb, boxes)
            native = native_text_blocks(pdf_text_lines, decoded, image_size)
            if native is not None:
                return self._result(
                    decoded,
                    native,
                    image_size,
                    native_two_columns=has_native_columns(pdf_text_lines),
                )

        raster_boxes = self.boundaries.filter_prose_from_formula_boxes(rgb, boxes)
        whole_image = self._whole_image_formula(rgb, raster_boxes, min_text_score)
        if whole_image is not None:
            formulas, texts = [whole_image], []
        else:
            formulas = (
                decoded
                if decoded is not None and boxes == raster_boxes
                else self._decode_regions(rgb, raster_boxes)
            )
            formulas = self._recover_formula_regions(rgb, formulas, min_text_score)
            texts = self.text.read_around_formulas(
                rgb, tuple(block.box for block in formulas), min_text_score
            )
            texts.extend(block for block in formulas if block.kind == "text")
            formulas = [block for block in formulas if block.kind != "text"]
            formulas, texts = self.boundaries.attach_formula_notes(rgb, formulas, texts)
        if pdf_text_lines:
            texts = merge_pdf_structure(pdf_text_lines, texts, image_size)
        if not formulas and not texts:
            formulas = [self._full_image_formula(rgb, source="formula_fallback")]
        return self._result(formulas, texts, image_size)

    def _whole_image_formula(
        self, rgb: np.ndarray, boxes: tuple[FormulaBox, ...], min_text_score: float
    ) -> MathCraftBlock | None:
        if not boxes:
            return None
        has_inline = any(box.label == "embedding" for box in boxes)
        short_image = rgb.shape[0] <= 192
        single_line = (short_image or has_inline) and single_formula_line(rgb)
        if short_image:
            one_region = single_line
            if not one_region:
                bounds = [box_to_xyxy(box.box) for box in boxes]
                band = xyxy_to_box(
                    0,
                    max(0, min(box[1] for box in bounds) - 2),
                    rgb.shape[1],
                    min(rgb.shape[0], max(box[3] for box in bounds) + 2),
                )
                one_region = (
                    formula_boxes_ink_coverage(rgb, (band,))
                    >= _FORMULA_DOMINANT_MIN_INK_COVERAGE
                )
            if one_region and (arrows := self.structures.recognize_labeled_arrows(rgb)):
                return arrows
        if has_inline and single_line:
            linear = self.structures.recognize_linear_cjk_formula(rgb, min_text_score)
            if linear is not None:
                text, score = linear
                return MathCraftBlock(
                    "formula", full_image_box(rgb), text, score, "formula_rec"
                )
        if not _is_formula_dominant_image(rgb, boxes):
            return None
        block = self._full_image_formula(rgb, source="formula_rec")
        body, number = split_equation_number(block.text)
        block = replace(block, text=body) if number is not None else block
        repaired = self.structures.repair_formula(rgb, block, min_text_score) or block
        if number is not None:
            return replace(
                repaired,
                text=with_equation_number(repaired.text, number),
                is_display=True,
            )
        return repaired

    def _full_image_formula(self, rgb: np.ndarray, *, source: str) -> MathCraftBlock:
        text, score = self.formula.recognize(rgb)
        return MathCraftBlock(
            "formula",
            full_image_box(rgb),
            text,
            score,
            source,
            confidence_flags=latex_quality_flags(text),
        )

    def _decode_regions(
        self, rgb: np.ndarray, boxes: tuple[FormulaBox, ...]
    ) -> list[MathCraftBlock]:
        if not boxes:
            return []
        decoded = {
            index: block
            for index, box in enumerate(boxes)
            if (block := self._decode_arrow_region(rgb, box)) is not None
        }
        pending = [
            (index, box) for index, box in enumerate(boxes) if index not in decoded
        ]
        if pending:
            reads = self.formula.recognize_many(
                [
                    get_rotate_crop_image(rgb, box_to_points(box.box))
                    for _, box in pending
                ]
            )
            decoded.update(
                (index, _decoded_region(box, read))
                for (index, box), read in zip(pending, reads, strict=True)
            )
        return [decoded[index] for index in range(len(boxes))]

    def _decode_arrow_region(
        self, rgb: np.ndarray, box: FormulaBox
    ) -> MathCraftBlock | None:
        left, top, right, bottom = map(round, box_to_xyxy(box.box))
        height = bottom - top
        if not 12 <= height <= 192 or right - left < 2.4 * height:
            return None
        # The detector occasionally misses a short terminal symbol after an arrow.
        margin = round(height * 0.28)
        left, right = max(0, left - margin), min(rgb.shape[1], right + margin)
        top, bottom = max(0, top), min(rgb.shape[0], bottom)
        if block := self.structures.recognize_labeled_arrows(
            rgb[top:bottom, left:right]
        ):
            return replace(
                block,
                kind=box.label,
                box=xyxy_to_box(left, top, right, bottom),
                score=min(block.score, box.score),
            )
        return None

    def _recover_formula_regions(
        self, rgb: np.ndarray, blocks: list[MathCraftBlock], min_text_score: float
    ) -> list[MathCraftBlock]:
        covered: set[int] = set()
        for index, block in enumerate(blocks):
            if index in covered:
                continue
            is_cases = case_prefix(block.text) is not None
            if not is_cases and not (
                has_formula_fraction(block.text)
                or atomic_formula_script(block.text)
                or any(field is not None for _, field in formula_relations(block.text))
                or has_formula_annotation(block.text)
                or r"\sum" in block.text
                or "matrix}" in block.text
            ):
                continue
            expand_case = is_cases and block.kind != "isolated"
            if expand_case:
                # An inline detection can stop before the conditions.
                _, top, _, bottom = box_to_xyxy(block.box)
                band = xyxy_to_box(0, top, rgb.shape[1], bottom)
                if (
                    formula_boxes_ink_coverage(rgb, (band,))
                    < _FORMULA_DOMINANT_MIN_INK_COVERAGE
                ):
                    continue
                expanded = self.structures.repair_formula_conditions(
                    rgb,
                    replace(block, kind="isolated", box=full_image_box(rgb)),
                    min_text_score,
                )
                if expanded is None:
                    crop = get_rotate_crop_image(rgb, box_to_points(block.box))
                    repaired = self.structures.repair_formula_text_slots(crop, block)
                else:
                    repaired = (
                        self.structures.repair_formula_text_slots(rgb, expanded)
                        or expanded
                    )
            else:
                crop = get_rotate_crop_image(rgb, box_to_points(block.box))
                repaired = self.structures.repair_formula(crop, block, min_text_score)
            if repaired is None:
                continue
            blocks[index] = repaired
            area = box_area(repaired.box)
            covered.update(
                other_index
                for other_index, other in enumerate(blocks)
                if box_area(other.box) < area * 0.8
                and overlap_ratio(other.box, repaired.box) >= 0.95
            )
        blocks = [block for index, block in enumerate(blocks) if index not in covered]
        blocks = self.structures.recover_text_fractions_after_relation(rgb, blocks)
        blocks = self.structures.recover_text_sets_after_relation(rgb, blocks)
        return self.boundaries.repair_inline_formula_boundaries(rgb, blocks)

    def _result(
        self,
        formulas: list[MathCraftBlock],
        texts: list[MathCraftBlock],
        image_size: tuple[int, int],
        *,
        native_two_columns: bool | None = None,
    ) -> MixedRecognitionResult:
        formulas, texts = bind_equation_numbers(formulas, texts)
        blocks = resolve_formula_text_conflicts(texts + formulas, image_size=image_size)
        ordered = annotate_blocks(
            blocks, image_size=image_size, native_two_columns=native_two_columns
        )
        return MixedRecognitionResult(
            text=merge_blocks_text(ordered),
            regions=tuple(
                OCRRegion(block.box, block.text, block.score) for block in texts
            ),
            blocks=ordered,
            provider=self._provider.active_provider,
        )


def _is_formula_dominant_image(
    rgb: np.ndarray, formula_boxes: tuple[FormulaBox, ...]
) -> bool:
    if len(formula_boxes) != 1 or formula_boxes[0].label != "isolated":
        return False
    return (
        formula_boxes_ink_coverage(rgb, (formula_boxes[0].box,))
        >= _FORMULA_DOMINANT_MIN_INK_COVERAGE
    )


def _decoded_region(box: FormulaBox, read: tuple[str, float]) -> MathCraftBlock:
    text, score = read
    return MathCraftBlock(
        box.label,
        box.box,
        text,
        min(box.score, score),
        "formula_rec",
        confidence_flags=latex_quality_flags(text),
    )


def _offset_box(box: Box4P, x: int, y: int) -> Box4P:
    first, second, third, fourth = box
    return (
        (first[0] + x, first[1] + y),
        (second[0] + x, second[1] + y),
        (third[0] + x, third[1] + y),
        (fourth[0] + x, fourth[1] + y),
    )
