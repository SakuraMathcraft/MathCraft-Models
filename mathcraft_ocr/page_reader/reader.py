"""The page reader, stage by stage in the order :meth:`PageReader.read` runs them:

1. prepare: two polarities in one capture (:mod:`.regions`), polarity and paper (:mod:`.prep`), text
   cut off at the capture's edges cleared (:mod:`.edges`);
2. detect formula boxes, uninformative ones dropped, pieces merged into the box around them;
3. one display formula, or a page (:mod:`.display`);
4. a one-display capture read as one formula with its equation number;
5. the formula boxes of a page read (Chinese runs as ``\\text{}``);
6. the text lines around the formulas;
7. layout and Markdown (:mod:`.layout`, :mod:`.page`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from ..geometry import points_to_box
from ..image import rgb_to_bgr
from . import (
    cjk,
    display,
    edges,
    equation_numbers,
    formula_lines,
    latex,
    layout,
    page,
    prep,
    regions,
    rules,
)
from .blocks import Block, Box4, Region
from .crops import get_crop_image
from .models import FormulaBox, Models, ctc_score
from .polarity import normalize_polarity

CONTAINED = 0.8
_LEFT_RIGHT = re.compile(r"\\(?:left|right)\b")


@dataclass
class PageResult:
    """The page as Markdown, the text segments read and every block in reading order."""

    text: str
    regions: list[Region]
    blocks: list[Block]
    provider: str

    def to_json(self) -> dict:
        return {
            "text": self.text,
            "regions": [r.to_json() for r in self.regions],
            "blocks": [b.to_json() for b in self.blocks],
            "provider": self.provider,
        }


def _xyxy(f: FormulaBox) -> tuple[float, float, float, float]:
    return (f.box[0][0], f.box[0][1], f.box[2][0], f.box[2][1])


def _pixels(box, w: int, h: int) -> tuple[int, int, int, int]:
    """A float box as whole pixels (floor/ceil), clipped to the image."""
    x1, y1, x2, y2 = box
    return (int(max(np.floor(x1), 0.0)), int(max(np.floor(y1), 0.0)),
            min(int(max(np.ceil(x2), 0.0)), w), min(int(max(np.ceil(y2), 0.0)), h))


def full_image_box(width: int, height: int) -> Box4:
    return layout.xyxy_to_box(0.0, 0.0, float(width), float(height))


def merge_contained(boxes: list[FormulaBox]) -> list[FormulaBox]:
    """A box lying mostly inside a larger box is a piece of the same formula (NMS keeps it): the
    piece goes and the larger box grows to cover it."""
    rects = [_xyxy(f) for f in boxes]

    def area(r):
        return max(r[2] - r[0], 0.0) * max(r[3] - r[1], 0.0)

    def inside(a, b):
        inter = max(min(a[2], b[2]) - max(a[0], b[0]), 0.0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0.0)
        return area(b) > area(a) and inter >= CONTAINED * area(a)

    kept = []
    for f, r in zip(boxes, rects, strict=True):
        if any(inside(r, b) for b in rects):
            continue
        r = list(r)
        for p in rects:
            if inside(p, _xyxy(f)):
                r = [min(r[0], p[0]), min(r[1], p[1]), max(r[2], p[2]), max(r[3], p[3])]
        kept.append(replace(f, box=layout.xyxy_to_box(*r)))
    return kept


def is_runaway(text: str) -> bool:
    """A reading that ran away (the repetition flags, or :func:`has_repeated_span`)."""
    flags = latex.latex_quality_flags(text)
    return "repeated_token_run" in flags or "excessive_repeated_token" in flags or has_repeated_span(text)


def has_repeated_span(text: str) -> bool:
    """A span of 12 to 80 characters repeated four times in a row."""
    c = [ch for ch in text if not ch.isspace()]
    for p in range(12, min(80, len(c) // 4) + 1):
        run = 0
        for i in range(p, len(c)):
            run = run + 1 if c[i] == c[i - p] else 0
            if run >= 3 * p:
                return True
    return False


def cut_before_widest_gap(rgb: np.ndarray, box: Box4) -> Box4 | None:
    """The left part of a formula box up to its widest blank column run (at least 12 px and 0.8 box
    heights, starting past a fifth of the width), cut before the ink run in front of the gap when
    that run is narrow (an opening bracket). None when there is no such gap."""
    x1, y1, x2, y2 = layout.box_to_xyxy(box)
    cx1, cy1, cx2, cy2 = _pixels((x1, y1, x2, y2), rgb.shape[1], rgb.shape[0])
    if cx2 <= cx1 + 8 or cy2 <= cy1 + 4:
        return None
    h, w = float(cy2 - cy1), cx2 - cx1
    gray = np.float32(0.299) * rgb[cy1:cy2, cx1:cx2, 0].astype(np.float32)
    gray = gray + np.float32(0.587) * rgb[cy1:cy2, cx1:cx2, 1].astype(np.float32)
    gray = gray + np.float32(0.114) * rgb[cy1:cy2, cx1:cx2, 2].astype(np.float32)
    background = np.sort(gray.ravel())[(gray.size - 1) * 95 // 100]
    runs: list[list] = []  # [is_ink, start, end]
    for i, v in enumerate((gray < background - np.float32(40.0)).any(axis=0).tolist()):
        if runs and runs[-1][0] == v:
            runs[-1][2] = i + 1
        else:
            runs.append([v, i, i + 1])
    gaps = [i for i, r in enumerate(runs[1:-1], 1) if not r[0] and r[2] - r[1] >= max(12.0, 0.8 * h) and r[1] >= 0.2 * w]
    if not gaps:
        return None
    best = max(reversed(gaps), key=lambda i: runs[i][2] - runs[i][1])  # the last of equal widths
    before = runs[best - 1]
    cut = before[1] if before[2] - before[1] <= 0.6 * h and before[1] >= 0.2 * w else runs[best][1]
    return layout.xyxy_to_box(x1, y1, float(cx1 + cut), y2)


@dataclass
class TextCache:
    """A page's text readings kept between the two text passes of a reading: the detected lines, and
    each crop's reading (keyed by its box), so an unchanged crop is not read again."""

    detected: list | None = None
    readings: dict = field(default_factory=dict)

    def read(self, kind: str, boxes: list[Box4], crops: list[np.ndarray], recognize) -> list:
        """Readings of ``crops`` in order; the new ones from ``recognize(crops)`` in one call."""
        keys = [(kind, layout.box_to_xyxy(b)) for b in boxes]

        def known(key, crop):
            same = (r for c, r in self.readings.get(key, ()) if c.shape == crop.shape and np.array_equal(c, crop))
            return next(same, None)

        out = [known(k, c) for k, c in zip(keys, crops, strict=True)]
        missing = [i for i, r in enumerate(out) if r is None]
        for i, reading in zip(missing, recognize([crops[i] for i in missing]), strict=True):
            self.readings.setdefault(keys[i], []).append((crops[i], reading))
            out[i] = reading
        return out


class PageReader:
    """Reads one capture at a time with the given models (see the module doc)."""

    def __init__(self, models: Models, *, min_text_score: float = 0.45, provider: str = "") -> None:
        self.m = models
        self.min_text_score = min_text_score
        self.provider = provider
        self.text = TextCache()

    def read(self, rgb: np.ndarray) -> PageResult:
        self.text = TextCache()
        rgb = prep.prepare(normalize_polarity(regions.invert_dark_regions(regions.crop_to_content(rgb))))
        rgb = np.ascontiguousarray(rgb).copy()
        edges.clear_edge_fragments(rgb, self.m.text_rec)
        height, width = rgb.shape[:2]
        size = (width, height)

        detected = self.m.detect_formulas(rgb)
        formula_boxes = merge_contained(
            [f for f in detected if layout.is_informative_box(rgb, f.box, layout.InformativeParams.FORMULA)]
        )
        one_display = display.is_formula_dominant_image(rgb, formula_boxes)
        early_text = None
        if not one_display and formula_boxes:
            boxes = [f.box for f in formula_boxes]
            texts = self.mixed_text_ocr(rgb, boxes)
            one_display = not display.has_prose_line(texts, formula_boxes)
            early_text = (boxes, texts)

        if one_display:
            blocks = layout.annotate_blocks([self._whole(rgb, *self.read_numbered_formula(rgb), "formula_rec")], size)
            return PageResult(page.markdown(page.paragraphs(blocks), True), [], blocks, self.provider)

        if early_text is not None:
            formula_boxes = display.group_display_lines(formula_boxes, early_text[1])
        formula_blocks = self.read_formula_boxes(rgb, formula_boxes)
        all_formula_boxes = [f.box for f in formula_boxes]
        if early_text is not None and early_text[0] == all_formula_boxes:
            text_blocks = early_text[1]
        else:
            text_blocks = self.mixed_text_ocr(rgb, all_formula_boxes)

        text_blocks = equation_numbers.bind_equation_numbers(formula_blocks, text_blocks)
        blocks = [b.copy() for b in text_blocks] + formula_blocks
        if not blocks:
            blocks.append(self._whole(rgb, *self.formula_rgb(rgb), "formula_fallback"))
        ordered = layout.annotate_blocks(layout.resolve_formula_text_conflicts(blocks, size), size)
        found = [Region(b.bbox, b.text, b.score) for b in text_blocks]
        return PageResult(page.markdown(page.paragraphs(ordered), True), found, ordered, self.provider)

    @staticmethod
    def _whole(rgb: np.ndarray, text: str, score: float, source: str) -> Block:
        block = Block("formula", full_image_box(rgb.shape[1], rgb.shape[0]), text, score, source)
        block.confidence_flags = list(latex.latex_quality_flags(text))
        return block

    def read_numbered_formula(self, rgb: np.ndarray) -> tuple[str, float]:
        """One display formula: a number beside it is cut off and read alone, the formula read
        without it, the number written as ``\\tag{..}`` (also when the reading itself ends in
        ``\\tag``/``\\eqno``). The result always compiles."""
        norm = normalize_polarity(rgb)
        separated = equation_numbers.separate_equation_number(norm)
        if separated is not None:
            body_width, label = separated
            number = self.read_equation_numbers([label])[0]
            if number is not None:
                text, score = self.read_formula_body(np.ascontiguousarray(norm[:, :body_width]))
                text = formula_lines.make_compilable(text)
                if text.strip():
                    return equation_numbers.with_equation_number(text, number), score
        text, score = self.read_formula_body(rgb)
        text = formula_lines.make_compilable(text)
        number = equation_numbers.split_equation_number(text)[1]
        return (equation_numbers.with_equation_number(text, number) if number is not None else text), score

    def read_formula_body(self, rgb: np.ndarray) -> tuple[str, float]:
        """One image as one formula: Chinese runs as ``\\text{}``, a reading that runs away read again
        before its widest gap, tidied."""
        h, w = rgb.shape[:2]
        chinese = self.formula_rgb_chinese(rgb)
        text, score = chinese if chinese is not None else self.formula_rgb(rgb)
        if chinese is None and is_runaway(text):
            cut = cut_before_widest_gap(rgb, full_image_box(w, h))
            if cut is not None:
                x1, y1, x2, y2 = (int(max(v, 0.0)) for v in layout.box_to_xyxy(cut))
                again, again_score = self.formula_rgb(np.ascontiguousarray(rgb[y1 : min(y2, h), x1 : min(x2, w)]))
                if again.strip() and not is_runaway(again):
                    text, score = again, again_score
        return rules.tidy_latex(text), score

    def formula_rgb_chinese(self, rgb: np.ndarray) -> tuple[str, float] | None:
        """The image as one formula with its Chinese runs as ``\\text{}``; None without Chinese or
        when no placeholder reading fits."""
        found = self.chinese_regions(rgb)
        for round_ in range(cjk.ROUNDS if found else 0):
            glyphs = cjk.assign(len(found), round_)
            text, score = self.formula_rgb(cjk.paint_with(rgb, found, glyphs))
            substituted = cjk.substitute_with(text, found, glyphs)
            if substituted is not None:
                return substituted, score
        return None

    def formula_rgb(self, rgb: np.ndarray) -> tuple[str, float]:
        return formula_lines.recognize_formula_rgb(rgb, self.m.formula_rec, latex.severe_latex_quality_flags)

    def read_crops(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        return formula_lines.read_formulas(crops, self.m.formula_rec, latex.severe_latex_quality_flags)

    def read_equation_numbers(self, labels: list[np.ndarray]) -> list[str | None]:
        """Equation numbers cut off displays, read in one batch (None: not a number)."""
        read = self.m.formula_rec.recognize_many([np.ascontiguousarray(label) for label in labels]) if labels else []
        return [equation_numbers.read_equation_number(_LEFT_RIGHT.sub("", text), False) for text, _ in read]

    def read_formula_boxes(self, rgb: np.ndarray, boxes: list[FormulaBox]) -> list[Block]:
        """One block per formula box, in box order: numbered displays read without their number,
        Chinese runs painted as placeholders (each round with the next shape, at last plainly), every
        reading tidied and made compilable."""
        height, width = rgb.shape[:2]
        formula_boxes = list(boxes)
        numbers: list[str | None] = [None] * len(boxes)
        labels = []
        for i, f in enumerate(boxes):
            x1, y1, x2, y2 = (int(max(v, 0.0)) for v in layout.box_to_xyxy(f.box))
            x2, y2 = min(x2, width), min(y2, height)
            if f.label == "isolated" and x2 > x1 + 8 and y2 > y1 + 8:
                separated = equation_numbers.separate_equation_number(normalize_polarity(rgb[y1:y2, x1:x2]))
                if separated is not None:
                    labels.append((i, x1 + separated[0], separated[1]))
        for (i, body_right, _), number in zip(labels, self.read_equation_numbers([lb for *_, lb in labels]), strict=True):
            if number is not None:
                x1, y1, _, y2 = _xyxy(formula_boxes[i])
                formula_boxes[i] = replace(formula_boxes[i], box=layout.xyxy_to_box(x1, y1, float(body_right), y2))
                numbers[i] = number
        chinese = [self.chinese_regions_in_box(rgb, f) for f in formula_boxes]
        pending = [i for i, found in enumerate(chinese) if found]

        def painted(round_: int) -> np.ndarray:
            regions_ = [r for i in pending for r in chinese[i]]
            return cjk.paint_with(rgb, regions_, [g for i in pending for g in cjk.assign(len(chinese[i]), round_)])

        def crop(image: np.ndarray, i: int) -> np.ndarray:
            return get_crop_image(image, layout.box_to_points(formula_boxes[i].box), False)

        starred = painted(0) if pending else None
        results = self.read_crops([crop(starred if chinese[i] else rgb, i) for i in range(len(formula_boxes))])
        for round_ in range(cjk.ROUNDS):
            if not pending:
                break
            if round_ > 0:
                image = painted(round_)
                for i, r in zip(pending, self.read_crops([crop(image, i) for i in pending]), strict=True):
                    results[i] = r
            still = []
            for i in pending:
                text = cjk.substitute_with(results[i][0], chinese[i], cjk.assign(len(chinese[i]), round_))
                if text is None:
                    still.append(i)
                else:
                    results[i] = (text, results[i][1])
            pending = still
        for i, r in zip(pending, self.read_crops([crop(rgb, i) for i in pending]) if pending else [], strict=True):
            results[i] = r
        blocks = []
        for f, (text, score), number in zip(boxes, results, numbers, strict=True):
            text = rules.tidy_latex(text)
            letter = rules.lone_script_argument(text) if f.label == "embedding" else None
            block = Block(f.label, f.box, letter if letter is not None else text, min(f.score, score), "formula_rec")
            block.confidence_flags = list(latex.latex_quality_flags(block.text))
            block.text = formula_lines.make_compilable(block.text)
            if number is not None and block.text.strip():
                block.text = equation_numbers.with_equation_number(block.text, number)
            blocks.append(block)
        return blocks

    def chinese_regions(self, rgb: np.ndarray) -> list:
        h, w = rgb.shape[:2]
        det = self.detect_text_small_aware(rgb_to_bgr(rgb))
        return self.chinese_regions_with(rgb, [_pixels(layout.box_to_xyxy(points_to_box(p)), w, h) for p, _ in det])

    def chinese_regions_with(self, rgb: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list:
        if not cjk.any_chinese(rgb, boxes, self.m.text_rec):
            return []
        return cjk.find_regions(rgb, boxes, cjk.glyph_candidates(rgb), self.m.text_rec)

    def chinese_regions_in_box(self, rgb: np.ndarray, f: FormulaBox) -> list:
        """The Chinese runs inside a formula box, in page pixels: on a page from the page's text boxes
        clipped to the box, otherwise from the box's own detection."""
        x1, y1, x2, y2 = _pixels(_xyxy(f), rgb.shape[1], rgb.shape[0])
        if x2 < x1 + 4 or y2 < y1 + 4:
            return []
        crop = np.ascontiguousarray(rgb[y1:y2, x1:x2])
        if self.text.detected is None:
            found = self.chinese_regions(crop)
        else:
            boxes = []
            for points, _ in self.text.detected:
                a, b, c, d = _pixels(layout.box_to_xyxy(points_to_box(points)), x2, y2)
                a, b = max(a, x1), max(b, y1)
                if c > a and d > b:
                    boxes.append((a - x1, b - y1, c - x1, d - y1))
            found = self.chinese_regions_with(crop, boxes)
        return [replace(r, x1=r.x1 + x1, x2=r.x2 + x1, y1=r.y1 + y1, y2=r.y2 + y1) for r in found]

    def detect_text_small_aware(self, bgr: np.ndarray) -> list:
        """Text detection; a small page (longest side under 960 px) is detected enlarged to 960 px (at
        most 2x, when that is at least 1.25x) and the boxes scaled back."""
        h, w = bgr.shape[:2]
        scale = min(960.0 / max(h, w), 2.0) if max(h, w) > 0 else 1.0
        if scale < 1.25:
            return self.m.detect_text(bgr)
        sw, sh = int(np.floor(w * scale + 0.5)), int(np.floor(h * scale + 0.5))
        out = []
        for points, score in self.m.detect_text(cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_LINEAR)):
            p = points.astype(np.float32).copy()
            p[:, 0] = np.clip(p[:, 0] * (np.float32(w) / np.float32(sw)), np.float32(0), np.float32(w - 1))
            p[:, 1] = np.clip(p[:, 1] * (np.float32(h) / np.float32(sh)), np.float32(0), np.float32(h - 1))
            out.append((p, score))
        return out

    def mixed_text_ocr(self, rgb: np.ndarray, formula_boxes: list[Box4]) -> list[Block]:
        """Text lines detected on the page, split around the formula boxes, read from the page with the
        formulas painted white. A short piece between formulas that reads alone as one character or
        nothing takes its text from its line read whole, when that reading passes the score."""
        height, width = rgb.shape[:2]
        bgr = rgb_to_bgr(rgb)
        masked_bgr = rgb_to_bgr(layout.mask_boxes(rgb, formula_boxes, layout.formula_mask_margin(width, height)))
        if self.text.detected is None:
            self.text.detected = self.detect_text_small_aware(bgr)
        segments: list[Box4] = []
        lone: list[tuple[Box4, list[Box4]]] = []
        for points, _ in self.text.detected:
            text_box = points_to_box(points)
            if not layout.is_informative_box(bgr, text_box, layout.InformativeParams.TEXT):
                continue
            pieces = layout.split_text_box_around_formulas(text_box, formula_boxes)
            _, top, _, bottom = layout.box_to_xyxy(text_box)
            small = [p for p, r in ((p, layout.box_to_xyxy(p)) for p in pieces) if r[2] - r[0] <= bottom - top]
            if small and not (len(pieces) == 1 and layout.box_to_xyxy(pieces[0]) == layout.box_to_xyxy(text_box)):
                lone.append((text_box, small))
            segments += [p for p in pieces if layout.is_informative_box(masked_bgr, p, layout.InformativeParams.TEXT)]
        crops = [get_crop_image(masked_bgr, layout.box_to_points(s), True) for s in segments]
        readings = self.text.read("piece", segments, crops, self.m.text_rec.recognize)
        results = [[s, t, sc] for s, (t, sc) in zip(segments, readings, strict=True)]
        if lone:
            line_crops = [get_crop_image(masked_bgr, layout.box_to_points(line), True) for line, _ in lone]
            lines = self.text.read("line", [line for line, _ in lone], line_crops, self.m.text_rec.recognize_chars)
            for (line, small), chars, c in zip(lone, lines, line_crops, strict=True):
                lx1, _, lx2, _ = layout.box_to_xyxy(line)
                scale = (lx2 - lx1) / max(c.shape[1], 1)
                for piece in small:
                    key = layout.box_to_xyxy(piece)
                    own = next((r for r in results if layout.box_to_xyxy(r[0]) == key), None)
                    inside = [ch for ch in chars if key[0] <= lx1 + ch.x * scale < key[2]]
                    if (own is not None and len(own[1].strip()) > 1) or all(not ch.text.strip() for ch in inside):
                        continue
                    text, score = "".join(ch.text for ch in inside), ctc_score([ch.conf for ch in inside])
                    if score < self.min_text_score:
                        continue
                    if own is not None:
                        own[1], own[2] = text, score
                    else:
                        results.append([piece, text, score])
        return [
            Block("text", seg, text.strip(), score, "text_rec")
            for seg, text, score in results
            if text.strip() and not score < self.min_text_score
        ]
