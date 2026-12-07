"""Exercise polarity and narrow-strip handling without downloading OCR models."""

import cv2
import numpy as np
import pytest
from PIL import Image

import mathcraft_ocr.formula_pipeline as formula_pipeline_mod
import mathcraft_ocr.mixed_pipeline as mixed_pipeline_mod
import mathcraft_ocr.mixed_structure as mixed_structure_mod
import mathcraft_ocr.text_pipeline as text_pipeline_mod
from mathcraft_ocr.adapters.formula_detector import FormulaBox
from mathcraft_ocr.adapters.text_recognizer import PositionedWord
from mathcraft_ocr.equation_numbers import (
    bind_equation_numbers,
    separate_equation_number,
)
from mathcraft_ocr.formula_lines import (
    split_formula_line_crops,
    split_formula_line_groups,
)
from mathcraft_ocr.formula_structure import (
    case_rows,
    condition_parts,
    restore_leading_dot,
)
from mathcraft_ocr.image import (
    content_region,
    load_image_rgb,
    normalize_formula_polarity,
    prepare_formula_image,
)
from mathcraft_ocr.ink import ink_mask
from mathcraft_ocr.providers import ProviderInfo
from mathcraft_ocr.results import MathCraftBlock


def formula_strip():
    image = np.full((58, 663, 3), 255, dtype=np.uint8)
    for left, right in ((35, 275), (310, 425), (450, 505), (540, 610)):
        for x in range(left, right - 5, 9):
            image[22:38, x : x + 6] = 0
    image[17:22, 405:410] = 0
    return image


def test_dark_formula_normalization_preserves_pixels_and_geometry():
    expected = formula_strip()
    dark = 255 - expected
    original = dark.copy()
    assert np.array_equal(normalize_formula_polarity(dark), expected)
    assert np.array_equal(dark, original)
    assert normalize_formula_polarity(expected) is expected


@pytest.mark.parametrize("value", [0, 30, 255])
def test_blank_background_is_not_mistaken_for_light_ink(value):
    image = np.full((60, 500, 3), value, dtype=np.uint8)
    assert normalize_formula_polarity(image) is image


def test_dark_border_on_light_page_does_not_invert_text():
    image = formula_strip()
    image[:3] = image[-3:] = 0
    image[:, :3] = image[:, -3:] = 0
    assert normalize_formula_polarity(image) is image


def test_nonuniform_dark_image_is_not_inverted():
    gray = np.tile(np.linspace(0, 160, 300, dtype=np.uint8), (80, 1))
    image = np.repeat(gray[:, :, None], 3, axis=2)
    assert normalize_formula_polarity(image) is image


@pytest.mark.parametrize("width", [180, 663])
@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("as_pil", [False, True])
def test_formula_model_input_preserves_normalized_pixels(width, dark, as_pil):
    image = formula_strip()
    image = image[:, :width]
    source = 255 - image if dark else image
    if as_pil:
        source = Image.fromarray(source)
    assert np.array_equal(np.array(prepare_formula_image(source)), image)


@pytest.mark.parametrize("dark", [False, True])
def test_transparent_formula_corners_keep_the_opaque_background(tmp_path, dark):
    image = formula_strip()[:, :180]
    rgb = 255 - image if dark else image
    source = Image.fromarray(rgb).convert("RGBA")
    source.paste((0, 0, 0, 0), (0, 0, 8, 8))
    path = tmp_path / "formula.png"
    source.save(path)

    assert np.array_equal(load_image_rgb(path), rgb)
    assert np.array_equal(np.array(prepare_formula_image(source)), image)


@pytest.mark.parametrize("light_ink", [False, True])
def test_ink_on_transparency_gets_a_contrasting_canvas(light_ink):
    image = formula_strip()[:, :180]
    alpha = 255 - image[:, :, 0]
    ink = 255 if light_ink else 0
    source = Image.new("RGBA", (image.shape[1], image.shape[0]), (ink, ink, ink))
    source.putalpha(Image.fromarray(alpha))

    assert np.array_equal(np.array(prepare_formula_image(source)), image)


@pytest.mark.parametrize("scale", [1, 2])
def test_long_strip_cuts_are_polarity_independent_and_preserve_all_ink(scale):
    image = np.repeat(np.repeat(formula_strip(), scale, axis=0), scale, axis=1)
    light_groups = split_formula_line_groups(image)
    dark_groups = split_formula_line_groups(255 - image)
    assert len(light_groups) == len(dark_groups) == 1
    light_boxes = [crop.box for crop in light_groups[0].crops]
    assert len(light_boxes) >= 2
    assert light_boxes == [crop.box for crop in dark_groups[0].crops]
    for light, dark in zip(light_groups[0].crops, dark_groups[0].crops, strict=True):
        assert np.array_equal(
            np.array(prepare_formula_image(light.image)),
            np.array(prepare_formula_image(dark.image)),
        )
    covered = np.zeros(image.shape[:2], dtype=bool)
    for left, top, right, bottom in light_boxes:
        covered[top:bottom, left:right] = True
    assert np.all(covered[image[:, :, 0] < 128])


def test_long_single_word_without_safe_whitespace_is_not_cut():
    image = np.full((40, 600, 3), 255, dtype=np.uint8)
    for x in range(12, 580, 9):
        image[12:28, x : x + 7] = 0
    assert split_formula_line_groups(image) == ()


@pytest.mark.parametrize("dark", [False, True])
def test_adjacent_formula_rows_keep_neighboring_ink_outside_the_crop(dark):
    image = np.full((160, 460, 3), 255, dtype=np.uint8)
    columns = range(35, 375, 12)
    for left in columns:
        image[20:67, left : left + 5] = 0
        image[76:140, left : left + 5] = 0
    first, second = split_formula_line_crops(255 - image if dark else image)
    assert 67 <= first.box[3] <= second.box[1] <= 76
    assert np.count_nonzero(first.image == 0) == 47 * len(columns) * 5 * 3
    assert np.count_nonzero(second.image == 0) == 64 * len(columns) * 5 * 3


def test_mixed_formula_condition_preserves_the_math_image_between_prose():
    image = np.full((60, 180, 3), 255, dtype=np.uint8)
    image[20:40, 20:41] = 0
    image[10:50, 58:113] = 0
    image[20:40, 130:150] = 0
    recognized = (
        PositionedWord("当", 30, 30, 0.99),
        PositionedWord("1+{2", 66, 104, 0.1),
        PositionedWord("时", 140, 140, 0.99),
    )
    result = condition_parts(image, recognized, 0.45)
    assert result is not None
    prefix, formula, suffix = result
    assert (prefix, suffix) == (r"\text{当}", r"\text{时}")
    assert formula is not None
    assert np.count_nonzero(formula == 0) == 40 * 55 * 3


@pytest.mark.parametrize("dark", [False, True])
def test_wide_matrix_keeps_all_rows_and_columns_together(dark):
    image = np.full((80, 700, 3), 255, dtype=np.uint8)
    image[12:68, 12:15] = 0
    image[12:68, 685:688] = 0
    for top in (18, 48):
        for left in (50, 180, 310, 440, 570):
            image[top : top + 12, left : left + 20] = 0
    assert split_formula_line_groups(255 - image if dark else image) == ()


def test_dark_formula_whole_line_retry_keeps_normalized_pixels(monkeypatch, tmp_path):
    image = formula_strip()
    expected_groups = split_formula_line_groups(image)
    expected_crops = [crop.image for crop in expected_groups[0].crops]
    seen_batches = []
    seen_retries = []

    def recognize_images(images, *_args, **_kwargs):
        seen_batches.append(images)
        return [("x", 0.5) for _ in images]

    def recognize_image(image, *_args, **_kwargs):
        seen_retries.append(image)
        return ("x+y", 0.99)

    monkeypatch.setattr(
        formula_pipeline_mod, "recognize_formula_images", recognize_images
    )
    monkeypatch.setattr(
        formula_pipeline_mod, "recognize_formula_image", recognize_image
    )
    provider = ProviderInfo(
        available_providers=("CPUExecutionProvider",),
        active_provider="CPUExecutionProvider",
        device="cpu",
        gpu_requested=False,
        gpu_runtime_ok=False,
    )
    result = formula_pipeline_mod.FormulaPipeline(
        tmp_path, provider, "auto", 256
    ).recognize(255 - image)

    assert result == ("x+y", 0.99)
    assert len(seen_batches) == len(seen_retries) == 1
    assert len(seen_batches[0]) == len(expected_crops)
    for actual, expected in zip(seen_batches[0], expected_crops, strict=True):
        assert np.array_equal(actual, expected)
    boxes = [crop.box for crop in expected_groups[0].crops]
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[2] for box in boxes)
    bottom = max(box[3] for box in boxes)
    assert np.array_equal(seen_retries[0], image[top:bottom, left:right])


@pytest.mark.parametrize("dark", [False, True])
def test_mixed_detectors_share_normalized_image(monkeypatch, tmp_path, dark):
    from types import SimpleNamespace

    import mathcraft_ocr.runtime as runtime_mod
    import mathcraft_ocr.mixed_pipeline as mixed_pipeline_mod
    import mathcraft_ocr.text_pipeline as text_pipeline_mod

    image = np.full((40, 200, 3), 255, dtype=np.uint8)
    image[10:25, 10:20] = (30, 60, 90)
    plan = SimpleNamespace(
        ready=True,
        provider_info=SimpleNamespace(active_provider="CPUExecutionProvider"),
        model_dirs={
            model_id: tmp_path for model_id in runtime_mod.PROFILE_MODEL_IDS["mixed"]
        },
    )
    seen = []
    formula_inputs = []

    def detect_formulas(rgb, *_args):
        seen.append("formula")
        assert int(rgb[1, 1, 0]) == 255 and int(rgb[18, 14, 0]) < 100
        formula_inputs.append(rgb)
        return ()

    def detect_text(bgr, *_args):
        seen.append("text")
        assert np.array_equal(bgr, formula_inputs[0][:, :, ::-1])
        return (
            [np.array([[8, 8], [180, 8], [180, 30], [8, 30]], dtype=np.float32)],
            (0.99,),
        )

    monkeypatch.setattr(
        runtime_mod.MathCraftRuntime, "_warmup_selected_models", lambda *_args: plan
    )
    monkeypatch.setattr(
        runtime_mod.MathCraftRuntime, "_rec_batch_num", lambda *_args: 1
    )
    monkeypatch.setattr(mixed_pipeline_mod, "detect_formula_boxes", detect_formulas)
    monkeypatch.setattr(text_pipeline_mod, "detect_text_boxes", detect_text)
    monkeypatch.setattr(
        text_pipeline_mod,
        "recognize_pp_text_lines",
        lambda *_args, **_kwargs: [("text", 0.99)],
    )
    runtime = runtime_mod.MathCraftRuntime(auto_download=False)
    result = runtime.recognize_mixed(255 - image if dark else image)
    assert result.text == "text"
    assert seen == ["formula", "text"]


def test_mixed_conflict_preserves_prose_when_a_weak_formula_box_overlaps(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    import mathcraft_ocr.runtime as runtime_mod
    import mathcraft_ocr.formula_pipeline as formula_pipeline_mod
    import mathcraft_ocr.mixed_pipeline as mixed_pipeline_mod
    import mathcraft_ocr.text_pipeline as text_pipeline_mod
    from mathcraft_ocr.geometry import xyxy_to_box

    image = np.full((140, 300, 3), 255, dtype=np.uint8)
    for x in range(25, 275, 12):
        image[18:30, x : x + 7] = 80
    for x in (107, 142, 177):
        image[76:100, x : x + 12] = 0
    prose = FormulaBox(xyxy_to_box(15, 12, 285, 40), 0.26, "isolated")
    formula = FormulaBox(xyxy_to_box(95, 70, 205, 106), 0.90, "isolated")
    plan = SimpleNamespace(
        ready=True,
        provider_info=SimpleNamespace(active_provider="CPUExecutionProvider"),
        model_dirs={
            model_id: tmp_path for model_id in runtime_mod.PROFILE_MODEL_IDS["mixed"]
        },
    )
    monkeypatch.setattr(
        runtime_mod.MathCraftRuntime, "_warmup_selected_models", lambda *_args: plan
    )
    monkeypatch.setattr(
        runtime_mod.MathCraftRuntime, "_rec_batch_num", lambda *_args: 1
    )
    monkeypatch.setattr(
        mixed_pipeline_mod, "detect_formula_boxes", lambda *_args: (prose, formula)
    )
    monkeypatch.setattr(
        text_pipeline_mod,
        "detect_text_boxes",
        lambda *_args: ([np.array(prose.box)], (0.99,)),
    )
    monkeypatch.setattr(
        text_pipeline_mod,
        "recognize_pp_text_lines",
        lambda *_args, **_kwargs: [("下一节讨论这个公式的应用。", 0.99)],
    )

    def recognize_formulas(images, *_args, **_kwargs):
        assert len(images) == 1
        return [("x=y", 0.99)]

    monkeypatch.setattr(
        formula_pipeline_mod, "recognize_formula_images", recognize_formulas
    )
    result = runtime_mod.MathCraftRuntime(auto_download=False).recognize_mixed(image)
    assert [block.text for block in result.blocks] == [
        "下一节讨论这个公式的应用。",
        "x=y",
    ]


def test_complete_english_case_conditions_skip_the_han_probe(monkeypatch):
    from mathcraft_ocr.formula_structure import CaseRow
    from mathcraft_ocr.geometry import xyxy_to_box

    cell = np.full((32, 30, 3), 255, dtype=np.uint8)
    block = MathCraftBlock(
        "isolated",
        xyxy_to_box(0, 0, 30, 32),
        r"\begin{cases}1 & \mathrm{i f ~} x > 0 \\ 0 & \mathrm{o t h e r w i s e}\end{cases}",
        0.99,
    )
    monkeypatch.setattr(
        mixed_structure_mod, "case_rows", lambda _rgb: (CaseRow(cell, cell),) * 2
    )

    def unexpected_read(_images):
        pytest.fail("the condition columns already contain the prose")

    assert (
        mixed_structure_mod.repair_case_conditions(
            cell, block, 0.45, unexpected_read, unexpected_read, require_han=True
        )
        is None
    )


def test_piecewise_conditions_reuse_confident_scalar_values(monkeypatch):
    from mathcraft_ocr.formula_structure import CaseRow
    from mathcraft_ocr.geometry import xyxy_to_box

    cell = np.full((32, 30, 3), 255, dtype=np.uint8)
    block = MathCraftBlock(
        "isolated",
        xyxy_to_box(0, 0, 30, 32),
        r"\begin{cases} { 0, } & x \end{cases}",
        0.99,
    )
    monkeypatch.setattr(
        mixed_structure_mod, "case_rows", lambda _rgb: (CaseRow(cell, cell),)
    )

    def unexpected_formula(_images):
        pytest.fail("the scalar has already been read and the condition is prose")

    repaired = mixed_structure_mod.repair_case_conditions(
        cell,
        block,
        0.45,
        lambda _images: [(PositionedWord("否则", 8, 24, 0.99),)],
        unexpected_formula,
        require_han=True,
    )
    assert repaired is not None
    assert repaired.text == "\\begin{cases}\n{ 0, } & \\text{否则}\n\\end{cases}"
    assert repaired.score == block.score


def test_piecewise_value_recognition_retries_an_orphan_script(monkeypatch, tmp_path):
    from mathcraft_ocr.formula_structure import CaseRow
    from mathcraft_ocr.geometry import xyxy_to_box

    cell = np.full((32, 30, 3), 255, dtype=np.uint8)
    cell[10:22, 10:20] = 0
    block = MathCraftBlock(
        "isolated", xyxy_to_box(0, 0, 30, 32), r"\begin{cases}^1\end{cases}", 0.90
    )
    provider = ProviderInfo(
        available_providers=("CPUExecutionProvider",),
        active_provider="CPUExecutionProvider",
        device="cpu",
        gpu_requested=False,
        gpu_runtime_ok=False,
    )
    monkeypatch.setattr(
        mixed_structure_mod, "case_rows", lambda _rgb: (CaseRow(cell, cell),)
    )
    monkeypatch.setattr(
        text_pipeline_mod,
        "recognize_positioned_text",
        lambda *_args, **_kwargs: [(PositionedWord("否则", 8, 24, 0.99),)],
    )
    shapes = []

    def recognize_formulas(images, *_args, **_kwargs):
        shapes.append(images[0].shape)
        return [(r"^{1}", 0.99)] if len(shapes) == 1 else [("1", 0.90)]

    monkeypatch.setattr(
        formula_pipeline_mod, "recognize_formula_images", recognize_formulas
    )
    formula = formula_pipeline_mod.FormulaPipeline(tmp_path, provider, "auto", 256)
    prose = text_pipeline_mod.TextPipeline(tmp_path, tmp_path, provider, 1)
    repaired = mixed_structure_mod.MixedStructures(
        formula, prose
    ).repair_formula_conditions(cell, block, 0.45)
    assert repaired is not None
    assert repaired.text == "\\begin{cases}\n1 & \\text{否则}\n\\end{cases}"
    assert shapes == [cell.shape, (48, 56, 3)]


@pytest.mark.parametrize("has_han_neighbor", [True, False])
def test_inline_boundary_requires_prose_context_to_recover_han(
    monkeypatch, tmp_path, has_han_neighbor
):
    from mathcraft_ocr.geometry import xyxy_to_box
    from mathcraft_ocr.mixed_boundaries import MixedBoundaries

    provider = ProviderInfo(
        available_providers=("CPUExecutionProvider",),
        active_provider="CPUExecutionProvider",
        device="cpu",
        gpu_requested=False,
        gpu_runtime_ok=False,
    )
    formula = formula_pipeline_mod.FormulaPipeline(tmp_path, provider, "auto", 256)
    prose = text_pipeline_mod.TextPipeline(tmp_path, tmp_path, provider, 1)
    blocks = [
        MathCraftBlock("embedding", xyxy_to_box(60, 15, 80, 35), r"\Psi", 0.60),
        MathCraftBlock("embedding", xyxy_to_box(100, 15, 125, 35), r"^{90}", 0.85),
    ]

    def positioned(_crops, *, characters=False):
        if characters:
            neighbors = (
                (PositionedWord("成", 45, 60, 0.99),) if has_han_neighbor else ()
            )
            return [(*neighbors, PositionedWord("立", 65, 75, 0.99))]
        return [
            (PositionedWord("立", 2, 18, 0.99),),
            (PositionedWord("90", 2, 23, 0.99),),
        ]

    monkeypatch.setattr(prose, "read_positioned", positioned)
    image = np.full((50, 150, 3), 255, dtype=np.uint8)
    glyph, number = MixedBoundaries(formula, prose).repair_inline_formula_boundaries(
        image, blocks
    )

    assert (glyph.kind, glyph.text) == (
        ("text", "立") if has_han_neighbor else ("embedding", r"\Psi")
    )
    assert (number.kind, number.text) == ("embedding", "90")


def test_short_aligned_equation_tail_survives_annotation_filter():
    image = np.full((170, 500, 3), 255, dtype=np.uint8)
    for top in (15, 75):
        for left in range(30, 430, 15):
            image[top : top + 43, left : left + 6] = 0
    image[143:145, 30:45] = 0
    image[149:151, 30:45] = 0
    image[140:154, 55:65] = 0
    image[141:153, 455:480] = 0
    rows = split_formula_line_crops(image)
    assert len(rows) == 3
    assert rows[-1].box[1] <= 140 < 154 <= rows[-1].box[3]


def test_formula_text_slot_parser_preserves_nested_math_and_relation_scope():
    from mathcraft_ocr.formula_latex import (
        formula_relations,
        fraction_operand_ranges,
        recognized_cjk_slot,
    )

    formula = r"F _ {\overbrace{t}} = 1,\quad v_{\mathbb{H}}=\frac{P(\not{X})}{P(B)}"
    assert [formula[start:end] for start, end in fraction_operand_ranges(formula)] == [
        r"P(\not{X})",
        "P(B)",
    ]
    script_ranges = [
        field.span for _, field in formula_relations(formula) if field is not None
    ]
    assert [formula[start:end] for start, end in script_ranges] == [
        r"\overbrace{t}",
        r"\mathbb{H}",
    ]
    assert (
        recognized_cjk_slot("P(两次都命中)", allow_function=True)
        == r"P(\text{两次都命中})"
    )
    assert recognized_cjk_slot("总", allow_function=False) == r"\text{总}"
    assert recognized_cjk_slot("x+总", allow_function=False) is None


def test_equation_script_crops_ignore_equals_inside_a_lower_limit():
    from mathcraft_ocr.formula_structure import equation_relation_crops

    image = np.full((70, 245, 3), 255, dtype=np.uint8)
    for x, y, width in ((90, 29, 16), (208, 29, 16), (129, 57, 12)):
        image[y : y + 2, x : x + width] = 0
        image[y + 5 : y + 7, x : x + width] = 0
    image[32:46, 64:74] = 0
    image[33:46, 77:86] = 0
    image[17:27, 190:200] = 0

    first, second = equation_relation_crops(image, ("_", "^"))
    assert (first.left, second.left) == (90, 208)
    assert first.script is not None and second.script is not None
    assert first.script.box == (64, 31, 87, 47)
    assert second.script.box == (190, 16, 201, 28)


def test_atomic_formula_script_can_be_located_inside_a_fraction_operand():
    from mathcraft_ocr.formula_latex import atomic_formula_script
    from mathcraft_ocr.formula_structure import atomic_script_crop

    operand = r" { t _ { \sharp \sharp } } "
    field = atomic_formula_script(operand)
    assert field is not None and field.marker == "_"
    assert operand[slice(*field.span)].strip() == r"\sharp \sharp"
    image = np.full((39, 52, 3), 255, dtype=np.uint8)
    image[7:22, 12:20] = 0
    image[14:28, 21:34] = 0
    crop = atomic_script_crop(image, field.marker)
    assert crop is not None and crop.box == (21, 13, 35, 29)


def test_script_between_two_relations_is_replaced_once(monkeypatch, tmp_path):
    from mathcraft_ocr.geometry import full_image_box

    image = np.full((52, 125, 3), 255, dtype=np.uint8)
    for x in (20, 90):
        image[24:26, x : x + 16] = 0
        image[29:31, x : x + 16] = 0
    image[21:34, 47:57] = 0
    image[29:42, 60:74] = 0
    block = MathCraftBlock("embedding", full_image_box(image), r"n=n_{\sharp}=1", 0.9)
    provider = ProviderInfo(
        available_providers=("CPUExecutionProvider",),
        active_provider="CPUExecutionProvider",
        device="cpu",
        gpu_requested=False,
        gpu_runtime_ok=False,
    )
    formula = formula_pipeline_mod.FormulaPipeline(tmp_path, provider, "auto", 256)
    prose = text_pipeline_mod.TextPipeline(tmp_path, tmp_path, provider, 4)

    def read_lines(crops):
        assert len(crops) == 1
        return [("起始", 0.99)]

    monkeypatch.setattr(prose, "read_lines", read_lines)
    repaired = mixed_structure_mod.MixedStructures(
        formula, prose
    ).repair_formula_text_slots(image, block)
    assert repaired is not None and repaired.text == r"n=n_{\text{起始}}=1"


def test_repairing_a_case_subscript_keeps_unread_conditions_outside_the_box(
    monkeypatch, tmp_path
):
    from dataclasses import replace

    from mathcraft_ocr.geometry import xyxy_to_box

    image = np.full((48, 140, 3), 255, dtype=np.uint8)
    box = xyxy_to_box(0, 0, 70, 48)
    block = MathCraftBlock(
        "embedding", box, r"p_{\sharp}=\begin{cases}1\\0\end{cases}", 0.9
    )
    provider = ProviderInfo(
        available_providers=("CPUExecutionProvider",),
        active_provider="CPUExecutionProvider",
        device="cpu",
        gpu_requested=False,
        gpu_runtime_ok=False,
    )
    formula = formula_pipeline_mod.FormulaPipeline(tmp_path, provider, "auto", 256)
    prose = text_pipeline_mod.TextPipeline(tmp_path, tmp_path, provider, 4)
    pipeline = mixed_pipeline_mod.MixedPipeline(tmp_path, provider, formula, prose)
    monkeypatch.setattr(
        mixed_pipeline_mod, "formula_boxes_ink_coverage", lambda *_: 1.0
    )
    monkeypatch.setattr(mixed_pipeline_mod, "crop_ocr_box", lambda rgb, _: rgb[:, :70])
    monkeypatch.setattr(
        pipeline.structures, "repair_formula_conditions", lambda *_: None
    )

    def read_script(crop, region):
        assert crop.shape[:2] == (48, 70)
        return replace(region, text=region.text.replace(r"\sharp", r"\text{中奖}"))

    monkeypatch.setattr(pipeline.structures, "repair_formula_text_slots", read_script)
    monkeypatch.setattr(
        pipeline.boundaries,
        "repair_inline_formula_boundaries",
        lambda _, blocks: blocks,
    )
    (result,) = pipeline._recover_formula_regions(image, [block], 0.45)
    assert result.box == box and result.kind == "embedding"
    assert r"p_{\text{中奖}}" in result.text


def test_number_crop_requires_a_separate_parenthesized_group():
    image = np.full((80, 550, 3), 255, dtype=np.uint8)
    cv2.putText(
        image, "f(x) = x + 1", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2
    )
    assert separate_equation_number(image) is None
    cv2.putText(image, "(3.60)", (423, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    separated = separate_equation_number(image)
    assert separated is not None
    body, number = separated
    assert body.shape[1] < 423 and number.shape[0] < image.shape[0]


def test_spanning_delimiter_keeps_the_rows_of_a_display_together():
    image = np.full((90, 320, 3), 255, dtype=np.uint8)
    for y in (18, 57):
        for x in range(37, 282, 15):
            image[y : y + 14, x : x + 7] = 0
    assert len(split_formula_line_crops(image)) == 2
    curve = np.asarray(
        [(23, 10), (18, 16), (18, 36), (12, 44), (18, 52), (18, 72), (23, 78)],
        dtype=np.int32,
    )
    cv2.polylines(image, [curve], False, (0, 0, 0), 2)
    assert not split_formula_line_crops(image)


def test_number_binds_to_the_aligned_display_without_consuming_prose():
    from mathcraft_ocr.geometry import xyxy_to_box

    equation = MathCraftBlock(
        "isolated",
        xyxy_to_box(12, 20, 160, 92),
        r"\begin{aligned}x&=1\\y&=2\end{aligned}",
        0.99,
    )
    number = MathCraftBlock("text", xyxy_to_box(275, 44, 320, 66), "（3.60）", 0.99)
    reference = MathCraftBlock("text", xyxy_to_box(275, 103, 325, 125), "(3.61)", 0.99)
    formulas, prose = bind_equation_numbers([equation], [number, reference])
    assert prose == [reference]
    assert formulas[0].box == equation.box
    assert formulas[0].text == equation.text + "\n" + r"\tag{3.60}"

    adjacent = MathCraftBlock("embedding", xyxy_to_box(185, 42, 255, 60), "z=1", 0.99)
    assert bind_equation_numbers([equation, adjacent], [number]) == (
        [equation, adjacent],
        [number],
    )


def test_formula_notes_retain_the_following_continuation_in_the_display():
    from mathcraft_ocr.geometry import xyxy_to_box
    from mathcraft_ocr.mixed_boundaries import _assemble_annotated_equations

    rows = [
        MathCraftBlock("embedding", xyxy_to_box(10, y, 130, y + 19), latex, 0.97)
        for y, latex in ((8, "a=b"), (32, "=c"), (56, "=d"))
    ]
    notes = [
        MathCraftBlock("text", xyxy_to_box(left, y, 218, y + 19), value, 0.99)
        for left, y, value in ((147, 8, "初始条件"), (130, 32, "代入得"))
    ]
    prose = MathCraftBlock("text", xyxy_to_box(5, 87, 175, 106), "另一个段落。", 0.99)
    formulas, text = _assemble_annotated_equations(rows, [*notes, prose])
    assert text == [prose]
    (formula,) = formulas
    assert formula.kind == "isolated"
    assert all(
        part in formula.text for part in (r"\text{初始条件}", r"\text{代入得}", "&= d")
    )


def test_mixed_script_text_preserves_the_math_atom_confirmed_by_both_recognizers():
    from mathcraft_ocr.formula_latex import recognized_mixed_script

    assert (
        recognized_mixed_script("第 n 项", r"\mathfrak{H} \, n \, \sharp")
        == r"\text{第} n \text{项}"
    )
    assert recognized_mixed_script("第 n 项", r"\sharp m \sharp") is None
    assert recognized_mixed_script("第 n 项", r"\sharp n+m \sharp") is None


def test_successive_fractions_get_distinct_operand_slots():
    from mathcraft_ocr.mixed_structure import _equation_text_slots

    image = np.full((74, 280, 3), 255, dtype=np.uint8)
    for x in (26, 122):
        image[34:36, x : x + 14] = 0
        image[40:42, x : x + 14] = 0
    for left, right in ((47, 108), (148, 260)):
        image[36:38, left:right] = 0
        for y in (14, 49):
            image[y : y + 12, left + 8 : right - 8] = 0
    latex = r"x=\frac{c}{v}=\frac{\sharp\sharp}{\pi\pi}"
    fields = _equation_text_slots(image, latex)
    assert [(latex[slice(*span)], kind) for span, _, kind in fields] == [
        ("c", "operand"),
        ("v", "operand"),
        (r"\sharp\sharp", "operand"),
        (r"\pi\pi", "operand"),
    ]


def test_nested_fraction_is_rebuilt_from_separately_read_operands(
    monkeypatch, tmp_path
):
    from mathcraft_ocr.mixed_fractions import recognize_text_fraction

    image = np.full((104, 290, 3), 255, dtype=np.uint8)
    image[32:34, 12:146] = 0
    image[64:66, 9:149] = 0
    for y in (10, 42, 76):
        for x in (25, 46, 67, 88, 109):
            image[y : y + 13, x : x + 9] = 0
    image[53:55, 167:182] = 0
    image[59:61, 167:182] = 0
    image[49:66, 202:252] = 0
    provider = ProviderInfo(
        available_providers=("CPUExecutionProvider",),
        active_provider="CPUExecutionProvider",
        device="cpu",
        gpu_requested=False,
        gpu_runtime_ok=False,
    )
    prose = text_pipeline_mod.TextPipeline(tmp_path, tmp_path, provider, 4)

    def read_lines(crops):
        assert len(crops) == 4
        return [
            (value, 0.98) for value in ("=平均速度", "实际产量", "理论产量", "反应时间")
        ]

    monkeypatch.setattr(prose, "read_lines", read_lines)
    assert recognize_text_fraction(image, prose.read_lines) == (
        r"\frac{\frac{\text{实际产量}}{\text{理论产量}}}{\text{反应时间}} = \text{平均速度}",
        0.98,
    )


def test_piecewise_rows_survive_a_short_detector_crop():
    image = np.full((70, 190, 3), 255, dtype=np.uint8)
    brace = np.asarray(
        [(44, 3), (39, 9), (39, 26), (34, 34), (39, 41), (39, 58), (44, 65)],
        dtype=np.int32,
    )
    cv2.polylines(image, [brace], False, (0, 0, 0), 2)
    for y in (10, 43):
        image[y : y + 15, 56:78] = 0
        image[y : y + 15, 111:154] = 0
    rows = case_rows(image)
    assert len(rows) == 2
    assert all(row.value.shape[0] == row.condition.shape[0] for row in rows)
    assert all((row.value == 0).any() and (row.condition == 0).any() for row in rows)


def test_leading_math_accent_requires_separate_ink_above_the_stem():
    image = np.full((33, 77, 3), 255, dtype=np.uint8)
    image[6:23, 3:8] = 0
    image[19:23, 3:27] = 0
    image[5:13, 21:27] = 0
    source = r"L ^ { p }"
    assert restore_leading_dot(image, source) == source
    image[1:5, 9:12] = 0
    assert restore_leading_dot(image, source) == r"\dot{L} ^ { p }"


@pytest.mark.parametrize("inverse", [False, True])
def test_inset_canvas_detection_preserves_ink_and_handles_both_polarities(inverse):
    image = np.full((120, 260, 3), 35, dtype=np.uint8)
    image[25:95, 20:240] = 248
    image[44:72, 52:59] = 8
    image[52:61, 84:205] = 8
    candidate = 255 - image if inverse else image
    left, top, right, bottom = content_region(candidate)
    assert left <= 52 < 205 < right and top <= 44 < 72 < bottom
    assert 20 <= left and right <= 240 and 25 <= top and bottom <= 95


def test_contrast_mask_keeps_strokes_across_a_shaded_background():
    gradient = np.linspace(236, 115, 240, dtype=np.uint8)
    image = np.broadcast_to(gradient[None, :, None], (80, 240, 3)).copy()
    for x in (30, 115, 192):
        image[24:54, x : x + 4] = 32
    mask = ink_mask(image)
    assert mask[34, 31] and mask[34, 116] and mask[34, 193]
    assert not mask[34, [10, 80, 150, 210]].any()


def test_tilted_canvas_wedges_do_not_become_formula_rows():
    image = np.full((90, 350, 3), 248, dtype=np.uint8)
    cv2.fillPoly(
        image,
        [
            np.asarray([(0, 0), (349, 0), (0, 16)], dtype=np.int32),
            np.asarray([(0, 89), (349, 89), (349, 73)], dtype=np.int32),
        ],
        (5, 5, 5),
    )
    image[34:52, 58:67] = 12
    image[43:49, 88:260] = 12
    mask = ink_mask(image)
    assert not mask[:17].any() and not mask[73:].any()
    assert mask[39, 62] and mask[46, 174]


def test_nested_fraction_spans_a_gap_in_row_projection():
    from mathcraft_ocr.formula_lines import _keep_fraction_bands_together

    mask = np.zeros((144, 274), dtype=bool)
    mask[73:75, 154:262] = True
    mask[82:97, 226:229] = True
    mask[107:109, 196:262] = True
    mask[116:130, 215:224] = True
    bands = [(12, 78), (96, 129)]
    assert _keep_fraction_bands_together(mask, bands) == [(12, 129)]

    mask[107:109, 250:] = False
    assert _keep_fraction_bands_together(mask, bands) == bands


def test_fraction_bar_keeps_a_highlighted_wide_formula_in_one_crop():
    image = np.full((80, 245, 3), 255, dtype=np.uint8)
    image[14:69, 58:234] = (255, 240, 120)
    for x in range(65, 211, 13):
        image[20:35, x : x + 6] = 0
    image[39:53, 10:16] = 0
    image[43:45, 27:44] = 0
    image[46:48, 27:44] = 0
    image[44:46, 63:225] = 0
    image[53:66, 136:144] = 0
    image[53:66, 149:157] = 0
    assert split_formula_line_groups(image) == ()


def test_same_whole_line_and_whole_image_retry_are_decoded_once(monkeypatch, tmp_path):
    from mathcraft_ocr.formula_lines import FormulaLineCrop, FormulaLineGroup

    image = np.full((48, 150, 3), 255, dtype=np.uint8)
    groups = (
        FormulaLineGroup(
            (
                FormulaLineCrop(image[:, :75], (0, 0, 75, 48)),
                FormulaLineCrop(image[:, 75:], (75, 0, 150, 48)),
            )
        ),
    )
    provider = ProviderInfo(
        available_providers=("CPUExecutionProvider",),
        active_provider="CPUExecutionProvider",
        device="cpu",
        gpu_requested=False,
        gpu_runtime_ok=False,
    )
    calls = []

    def read_image(crop, *_args, **_kwargs):
        calls.append(crop.shape)
        return "x == y", 0.9

    monkeypatch.setattr(
        formula_pipeline_mod, "split_formula_line_groups", lambda _: groups
    )
    monkeypatch.setattr(formula_pipeline_mod, "recognize_formula_image", read_image)
    monkeypatch.setattr(
        formula_pipeline_mod,
        "recognize_formula_images",
        lambda *_args, **_kwargs: [("x = =", 0.9), ("y", 0.9)],
    )
    pipeline = formula_pipeline_mod.FormulaPipeline(tmp_path, provider, "auto", 256)
    pipeline.recognize(image)
    assert calls == [image.shape]
