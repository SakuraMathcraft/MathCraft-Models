"""Recognize text embedded in mathematical structures."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


from .formula_latex import (
    atomic_formula_script,
    case_prefix,
    contains_han,
    formula_relations,
    fraction_operand_ranges,
    has_formula_fraction,
    linear_cjk_formula,
    recognized_cjk_slot,
    recognized_mixed_script,
    with_summation_text,
)
from .formula_latex import formula_text as tex_text
from .formula_pipeline import FormulaPipeline, mean_score
from .formula_structure import (
    atomic_script_crop,
    case_rows,
    condition_parts,
    equation_relation_crops,
    formula_annotation_crop,
    fraction_operand_crops,
    has_condition_prose,
    labeled_arrow_parts,
    matrix_cell_fields,
    pad_formula_fragment,
    summation_text_crops,
    text_set_after_relation,
)
from .geometry import (
    box_to_xyxy,
    full_image_box,
    overlap_ratio,
    xyxy_to_box,
)
from .image import rgb_to_bgr
from .latex_quality import (
    SEVERE_LATEX_QUALITY_FLAGS,
    has_severe_latex_quality_issue,
    latex_quality_flags,
)
from .mixed_fractions import recognize_text_fraction
from .results import MathCraftBlock
from .text_pipeline import TextPipeline

_PROSE_CONFIRMATION_SCORE = 0.85
_HAN_LETTERS = re.compile(r"[\u3400-\u9fff]")


class MixedStructures:
    def __init__(self, formula: FormulaPipeline, text: TextPipeline) -> None:
        self.formula = formula
        self.text = text

    def recognize_linear_cjk_formula(
        self, rgb: np.ndarray, min_text_score: float
    ) -> tuple[str, float] | None:
        result = self.text.recognize(
            rgb, min_text_score=max(min_text_score, _PROSE_CONFIRMATION_SCORE)
        )
        if len(result.regions) != 1:
            return None
        line = result.regions[0]
        latex = linear_cjk_formula(line.text)
        return (latex, line.score) if latex is not None else None

    def recognize_labeled_arrows(self, rgb: np.ndarray) -> MathCraftBlock | None:
        fragments, images, arrows = labeled_arrow_parts(rgb)
        if not arrows:
            return None
        reads = self.text.read_lines(
            [rgb_to_bgr(image) for image in images],
        )
        labels = [
            recognized_cjk_slot(text, allow_function=False)
            for text, score in reads
            if score >= _PROSE_CONFIRMATION_SCORE
        ]
        if len(labels) != len(arrows) or any(label is None for label in labels):
            return None
        scores = self.formula.decode_batch(
            list(fragments),
        )
        if any(
            not text
            or text.startswith(("^", "_"))
            or has_severe_latex_quality_issue(text)
            for text, _ in scores
        ):
            return None
        pieces = [scores[0][0]]
        for arrow, label, (text, _) in zip(arrows, labels, scores[1:], strict=True):
            pieces.extend((f"{arrow}{{{label}}}", text))
        latex = " ".join(pieces)
        return MathCraftBlock(
            kind="formula",
            box=full_image_box(rgb),
            text=latex,
            score=min(mean_score(scores), mean_score(reads)),
            source="formula_rec",
            confidence_flags=latex_quality_flags(latex),
        )

    def recover_text_fractions_after_relation(
        self, rgb: np.ndarray, blocks: list[MathCraftBlock]
    ) -> list[MathCraftBlock]:
        """Recover a fraction with text operands missed by formula detection."""
        height, width = rgb.shape[:2]
        recovered = list(blocks)
        for index, block in enumerate(blocks):
            if not block.text.rstrip().endswith("="):
                continue
            x1, y1, x2, y2 = box_to_xyxy(block.box)
            line_height = y2 - y1
            left = max(0, int(x2) - 2)
            top = max(0, int(y1 - line_height))
            right = min(width, int(x2 + 3 * line_height))
            bottom = min(height, int(y2 + line_height))
            if right - left < 12:
                continue
            operands = fraction_operand_crops(rgb[top:bottom, left:right])
            if len(operands) != 2:
                continue
            first, second = operands
            bar_y = top + first.box[3]
            if first.box[0] > line_height or not y1 <= bar_y <= y2:
                continue
            fraction_box = xyxy_to_box(
                float(left + first.box[0]),
                float(top + first.box[1]),
                float(left + second.box[2]),
                float(top + second.box[3]),
            )
            if any(
                other_index != index and overlap_ratio(fraction_box, other.box) >= 0.5
                for other_index, other in enumerate(blocks)
            ):
                continue
            reads = self.text.read_lines(
                [rgb_to_bgr(part.image) for part in operands],
            )
            labels = [
                recognized_cjk_slot(text, allow_function=True)
                for text, score in reads
                if score >= _PROSE_CONFIRMATION_SCORE
            ]
            if len(labels) != 2 or not all(labels):
                continue
            numerator, denominator = labels
            fx1, fy1, fx2, fy2 = box_to_xyxy(fraction_box)
            latex = rf"{block.text} \frac{{{numerator}}}{{{denominator}}}"
            recovered[index] = replace(
                block,
                text=latex,
                box=xyxy_to_box(min(x1, fx1), min(y1, fy1), max(x2, fx2), max(y2, fy2)),
                confidence_flags=latex_quality_flags(latex),
            )
        return recovered

    def repair_formula_text_slots(
        self,
        crop: np.ndarray,
        block: MathCraftBlock,
    ) -> MathCraftBlock | None:
        lower = summation_text_crops(crop, block.text)
        if lower:
            main, limit = lower
            ((text, score),) = self.text.read_lines(
                [rgb_to_bgr(limit)],
                batch_size=1,
            )
            label = recognized_cjk_slot(text, allow_function=False, allow_variable=True)
            if score >= _PROSE_CONFIRMATION_SCORE and label:
                latex, formula_score = self.formula.decode(
                    main,
                )
                rebuilt = with_summation_text(latex, label)
                if rebuilt and not has_severe_latex_quality_issue(rebuilt):
                    return replace(
                        block,
                        text=rebuilt,
                        score=min(block.score, formula_score, score),
                        confidence_flags=latex_quality_flags(rebuilt),
                    )
        entries = [
            (field, image, "matrix")
            for field, image in matrix_cell_fields(crop, block.text)
        ]
        has_matrix = bool(entries)
        if (
            r"\begin" in block.text
            and not has_matrix
            and case_prefix(block.text) is None
        ):
            return None
        fraction_ranges = fraction_operand_ranges(block.text)
        if fraction_ranges and not has_matrix:
            entries.extend(
                (field, operand.image, "operand")
                for field, operand in zip(
                    fraction_ranges, fraction_operand_crops(crop), strict=False
                )
                if not atomic_formula_script(block.text[slice(*field)])
            )
        if not has_matrix:
            entries.extend(_equation_text_slots(crop, block.text))
        if annotation := formula_annotation_crop(crop, block.text):
            field, image = annotation
            entries.append((field, image, "annotation"))
        if not entries:
            return None
        # A script between two relations can be located from either side.
        entries = list({entry[0]: entry for entry in entries}.values())
        reads = self.text.read_lines(
            [
                rgb_to_bgr(pad_formula_fragment(image) if kind == "matrix" else image)
                for _, image, kind in entries
            ],
        )
        replacements = []
        matrix_uncertain = []
        for (field, _, kind), (text, score) in zip(entries, reads, strict=True):
            threshold = 0.93 if kind == "base" else _PROSE_CONFIRMATION_SCORE
            if score < threshold:
                if kind == "matrix" and score >= 0.65 and _HAN_LETTERS.fullmatch(text):
                    matrix_uncertain.append((field, text))
                continue
            label = recognized_cjk_slot(
                text,
                allow_function=kind == "operand",
                allow_variable=kind == "annotation",
            )
            if label is None and kind == "script":
                label = recognized_mixed_script(text, block.text[slice(*field)])
            if label is not None and (
                kind != "base" or len("".join(text.split())) >= 2
            ):
                replacements.append((field, label))
        if replacements and matrix_uncertain:
            fields = {field for field, _ in matrix_uncertain}
            crops = {field: crop for field, crop, _ in entries if field in fields}
            verified = self.text.read_lines(
                [rgb_to_bgr(crops[field]) for field, _ in matrix_uncertain],
                batch_size=1,
            )
            replacements.extend(
                (field, tex_text(text))
                for (field, text), (confirmed, score) in zip(
                    matrix_uncertain, verified, strict=True
                )
                if text == confirmed and score >= 0.65
            )
        if not replacements:
            return None
        latex = block.text
        previous = len(latex)
        for (start, end), label in sorted(replacements, reverse=True):
            if end <= previous:
                latex = latex[:start] + label + latex[end:]
                previous = start
        flags = latex_quality_flags(latex)
        if set(flags) & SEVERE_LATEX_QUALITY_FLAGS:
            return None
        return replace(block, text=latex, confidence_flags=flags)

    def recover_text_sets_after_relation(
        self, rgb: np.ndarray, blocks: list[MathCraftBlock]
    ) -> list[MathCraftBlock]:
        height, width = rgb.shape[:2]
        recovered = list(blocks)
        candidates = []
        for index, block in enumerate(blocks):
            relation = re.fullmatch(r"([A-Za-z])\s*=", block.text)
            if block.kind != "embedding" or relation is None:
                continue
            x1, y1, x2, y2 = box_to_xyxy(block.box)
            line_height = y2 - y1
            left = max(0, round(x1))
            top = max(0, round(y1 - line_height * 0.12))
            right = min(width, round(x2 + line_height * 10))
            bottom = min(height, round(y2 + line_height * 0.12))
            if right - x2 >= line_height * 2:
                candidates.append(
                    (index, relation[1], left, top, bottom, rgb[top:bottom, left:right])
                )
        if not candidates:
            return recovered
        reads = self.text.read_positioned(
            [rgb_to_bgr(crop) for *_, crop in candidates],
        )
        for (index, relation, left, top, bottom, crop), words in zip(
            candidates, reads, strict=True
        ):
            result = text_set_after_relation(
                crop, words, relation, _PROSE_CONFIRMATION_SCORE
            )
            if result is None:
                continue
            latex, end = result
            box = xyxy_to_box(left, top, left + end, bottom)
            if any(
                other != index and overlap_ratio(block.box, box) > 0.25
                for other, block in enumerate(blocks)
            ):
                continue
            recovered[index] = replace(
                blocks[index], box=box, text=latex, confidence_flags=()
            )
        return recovered

    def repair_formula_conditions(
        self,
        crop: np.ndarray,
        block: MathCraftBlock,
        min_text_score: float,
    ) -> MathCraftBlock | None:
        prefix = case_prefix(block.text)
        if prefix is None:
            return None
        rows = case_rows(crop)
        if not rows:
            return None
        text_height = min(row.condition.shape[0] for row in rows)
        text_images = []
        for row in rows:
            # Use a consistent baseline-height view for the text recognizer.
            # The complete row still goes to the math recognizer.
            top = (row.condition.shape[0] - text_height) // 2
            text_images.append(rgb_to_bgr(row.condition[top : top + text_height]))
        recognized = self.text.read_positioned(
            text_images,
        )
        if not any(has_condition_prose(item) for item in recognized):
            return None
        conditions = []
        for row, item in zip(rows, recognized, strict=True):
            parts = condition_parts(row.condition, item, min_text_score)
            if parts is None:
                return None
            conditions.append(parts)
        images = [row.value for row in rows] + [
            image for _, image, _ in conditions if image is not None
        ]
        results = self.formula.decode_batch(
            images,
        )
        orphan_indices = [
            index
            for index, (text, _) in enumerate(results)
            if text.startswith(("^", "_"))
        ]
        if orphan_indices:
            retries = self.formula.decode_batch(
                [pad_formula_fragment(images[index]) for index in orphan_indices],
            )
            for index, result in zip(orphan_indices, retries, strict=True):
                results[index] = result
        if any(
            not text
            or text.startswith(("^", "_"))
            or has_severe_latex_quality_issue(text)
            for text, _ in results
        ):
            return None
        values = results[: len(rows)]
        math_conditions = iter(results[len(rows) :])
        formatted = []
        for (value, _), (before, image, after) in zip(values, conditions, strict=True):
            math = next(math_conditions)[0] if image is not None else ""
            condition = " ".join(part for part in (before, math, after) if part)
            formatted.append(f"{value} & {condition}")
        body = " \\\\\n".join(formatted)
        text = f"{prefix} \\begin{{cases}}\n{body}\n\\end{{cases}}".strip()
        flags = latex_quality_flags(text)
        if set(flags) & (SEVERE_LATEX_QUALITY_FLAGS | {"unbalanced_left_right"}):
            return None
        return replace(
            block,
            text=text,
            score=min(block.score, mean_score(results)),
            confidence_flags=flags,
        )

    def repair_formula(
        self, crop: np.ndarray, block: MathCraftBlock, min_text_score: float
    ) -> MathCraftBlock | None:
        if has_formula_fraction(block.text) and case_prefix(block.text) is None:
            if fraction := recognize_text_fraction(crop, self.text):
                latex, score = fraction
                return replace(
                    block,
                    text=latex,
                    score=min(block.score, score),
                    confidence_flags=latex_quality_flags(latex),
                )
        conditions = self.repair_formula_conditions(crop, block, min_text_score)
        return self.repair_formula_text_slots(crop, conditions or block) or conditions


def _equation_text_slots(
    crop: np.ndarray, latex: str
) -> list[tuple[tuple[int, int], np.ndarray, str]]:
    entries: list[tuple[tuple[int, int], np.ndarray, str]] = []
    prefix = case_prefix(latex)
    text = latex if prefix is None else prefix
    multiple_fractions = has_formula_fraction(text) and not fraction_operand_ranges(
        text
    )
    if r"\begin" in text or (
        "_" not in text and "^" not in text and not multiple_fractions
    ):
        return entries

    def atomic(image: np.ndarray, start: int, end: int) -> None:
        operand = latex[start:end]
        if (field := atomic_formula_script(operand)) and not contains_han(operand):
            part = atomic_script_crop(image, field.marker)
            if part is not None:
                left, right = field.span
                entries.append(((left + start, right + start), part.image, "script"))

    def rhs(image: np.ndarray, start: int, end: int) -> None:
        if not image.size:
            return
        ranges = fraction_operand_ranges(latex[start:end])
        if not ranges:
            atomic(image, start, end)
            return
        if not multiple_fractions and not any(
            atomic_formula_script(latex[start + left : start + right])
            for left, right in ranges
        ):
            return
        for (left, right), operand in zip(
            ranges, fraction_operand_crops(image), strict=False
        ):
            absolute = start + left, start + right
            latex_operand = latex[slice(*absolute)]
            if atomic_formula_script(latex_operand):
                atomic(operand.image, *absolute)
            elif multiple_fractions and not contains_han(latex_operand):
                entries.append((absolute, operand.image, "operand"))

    relations = formula_relations(text)
    if not relations:
        rhs(crop, 0, len(text))
        return entries
    positions = equation_relation_crops(
        crop, tuple(field.marker if field else None for _, field in relations)
    )
    if not positions:
        return entries
    for index, (position, (equal, field)) in enumerate(
        zip(positions, relations, strict=True)
    ):
        if field is not None and position.script is not None:
            start, end = field.span
            script = position.script
            if not contains_han(text[start:end]):
                entries.append((field.span, script.image, "script"))
            if index == 0 and field.marker == "_":
                marker = text.rfind("_", 0, start)
                base_text = text[:marker].strip()
                if (
                    base_text
                    and not contains_han(base_text)
                    and not re.fullmatch(r"[A-Za-z]|\\[A-Za-z]+", base_text)
                ):
                    left, top, _, bottom = script.box
                    base = crop[max(0, top - 2 * (bottom - top)) : bottom, :left]
                    if base.size:
                        entries.append(((0, marker), base, "base"))

        last = index + 1 == len(relations)
        end = len(text) if last else relations[index + 1][0]
        right = crop.shape[1] if last else positions[index + 1].left
        rhs(crop[:, position.right : right], equal + 1, end)
    return entries
