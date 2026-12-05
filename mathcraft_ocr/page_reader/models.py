"""The four models as the page reader calls them, on the package's own adapters. The formula
recogniser runs in chunks of :data:`BATCH_SIZE` on every device (int8 results depend on the batch),
up to 512 tokens, on the image as given (the reader prepares every image itself). The text
recogniser also returns each kept CTC step as a character with its centre x in the crop."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..adapters.common import create_session
from ..adapters.formula_detector import FormulaBox, detect_formula_boxes
from ..adapters.formula_inference import formula_decoder, load_formula_sessions
from ..adapters.formula_recognizer import (
    _generate_formula_tokens,
    _load_generation_ids,
    _load_processor,
)
from ..adapters.text_detector import detect_text_boxes
from ..profiles import (
    FORMULA_DETECTOR_ID,
    FORMULA_RECOGNIZER_ID,
    TEXT_DETECTOR_ID,
    TEXT_RECOGNIZER_ID,
    resolve_formula_variant,
)

BATCH_SIZE = 8
REC_IMG_H, REC_IMG_W = 48, 320

__all__ = ["BATCH_SIZE", "FormulaBox", "FormulaRecognizer", "Models", "RecChar", "TextRecognizer", "ctc_score"]


class FormulaRecognizer:
    def __init__(self, model_dir: Path, provider_info, *, batch_size: int = BATCH_SIZE) -> None:
        root = Path(model_dir)
        self.provider_info = provider_info
        self.batch_size = max(1, batch_size)
        self.variant = resolve_formula_variant(provider_info.active_provider, "auto")
        self.processor = _load_processor(str(root))
        self.sessions = load_formula_sessions(root, provider_info, self.variant)
        self.decoder_start_id, self.eos_id = _load_generation_ids(root, self.processor.tokenizer)

    def recognize_one(self, rgb: np.ndarray) -> tuple[str, float]:
        return self.recognize_many([rgb])[0]

    def recognize_many(self, images: list[np.ndarray]) -> list[tuple[str, float]]:
        """``(text, score)`` per image, in chunks of the batch size (1 for a single image)."""
        batch = self.batch_size if len(images) > 1 else 1
        results = []
        for start in range(0, len(images), batch):
            chunk = images[start : start + batch]
            pixels = self.processor(images=[Image.fromarray(np.ascontiguousarray(i)) for i in chunk], return_tensors="np")
            decoder = formula_decoder(self.sessions, np.asarray(pixels["pixel_values"]), self.provider_info, self.variant)
            ids, scores, repeated = _generate_formula_tokens(
                decoder, batch_size=len(chunk), decoder_start_id=self.decoder_start_id, eos_id=self.eos_id, max_new_tokens=512
            )
            for token_ids, token_scores, stop in zip(ids, scores, repeated, strict=True):
                score = float(sum(token_scores) / len(token_scores)) if token_scores else 0.0
                text = self.processor.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
                results.append((text, min(score, 0.5) if stop else score))
            del decoder
        return results


@dataclass(frozen=True)
class RecChar:
    text: str
    x: float
    conf: float


def ctc_score(probabilities: list[float]) -> float:
    """A decoded text's score: its steps' probabilities each rounded to 5 digits, their mean (0 for
    none) rounded to 5 digits."""
    conf = [float(f"{p:.5f}") for p in probabilities] or [0.0]
    return float(np.rint(float(np.sum(np.asarray(conf, dtype=np.float64))) / len(conf) * 100000.0) / 100000.0)


class TextRecognizer:
    """The PP-OCRv5 text recogniser with rapidocr's preprocessing, batching and CTC decoding."""

    def __init__(self, model_dir: Path, provider_info, *, max_batch: int = BATCH_SIZE) -> None:
        root = Path(model_dir)
        candidates = sorted(root.glob("**/*rec*.onnx"))
        if not candidates:
            raise FileNotFoundError(f"missing text recognizer model under {root}")
        self.session = create_session(candidates[0], provider_info)
        self.input_name = self.session.get_inputs()[0].name
        keys = (root / "ppocrv5_keys.txt").read_bytes().decode("utf-8")
        # as rapidocr reads them: lines split on "\n", CR/LF stripped; blank first, a space last
        self.characters = ["blank", *(line.strip("\r\n") for line in keys.removesuffix("\n").split("\n")), " "]
        self.max_batch = max(1, max_batch)

    def recognize(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        return [("".join(c.text for c in chars), ctc_score([c.conf for c in chars])) for chars in self.recognize_chars(crops)]

    def recognize_chars(self, crops: list[np.ndarray]) -> list[list[RecChar]]:
        """Per crop, the kept CTC steps as characters with their centre x in crop pixels."""
        results: list[list[RecChar]] = [[] for _ in crops]
        ratios = [c.shape[1] / c.shape[0] for c in crops]
        order = list(np.argsort(np.asarray(ratios), kind="stable"))
        batch_num = min(len(crops), self.max_batch)
        for start in range(0, len(order), max(batch_num, 1)):
            chunk = order[start : start + batch_num]
            max_ratio = max([REC_IMG_W / REC_IMG_H] + [ratios[i] for i in chunk])
            width = int(REC_IMG_H * max_ratio)
            tensors = np.zeros((len(chunk), 3, REC_IMG_H, width), dtype=np.float32)
            for row, i in enumerate(chunk):
                h, w = crops[i].shape[:2]
                target = float(np.ceil(REC_IMG_H * (w / h)))
                resized_w = width if target > width else int(target)
                resized = cv2.resize(crops[i], (resized_w, REC_IMG_H)).astype(np.float32).transpose(2, 0, 1)
                tensors[row, :, :, :resized_w] = (resized / np.float32(255.0) - np.float32(0.5)) / np.float32(0.5)
            preds = self.session.run(None, {self.input_name: tensors})[0]
            idx, prob = preds.argmax(axis=2), preds.max(axis=2)
            for row, i in enumerate(chunk):
                h, w = crops[i].shape[:2]
                step_w = width / preds.shape[1] * (w / min(max(int(np.ceil(REC_IMG_H * w / h)), 1), width))
                prev = -1
                for s, k in enumerate(idx[row].tolist()):
                    if k not in (0, prev) and k < len(self.characters):
                        results[i].append(RecChar(self.characters[k], (s + 0.5) * step_w, float(prob[row, s])))
                    prev = k
        return results


class Models:
    """The four models, created once per reader."""

    def __init__(self, model_dirs: dict[str, Path], provider_info, *, batch_size: int = BATCH_SIZE) -> None:
        self.provider_info = provider_info
        self.formula_det_dir = Path(model_dirs[FORMULA_DETECTOR_ID])
        self.text_det_dir = Path(model_dirs[TEXT_DETECTOR_ID])
        self.formula_rec = FormulaRecognizer(model_dirs[FORMULA_RECOGNIZER_ID], provider_info, batch_size=batch_size)
        self.text_rec = TextRecognizer(model_dirs[TEXT_RECOGNIZER_ID], provider_info, max_batch=batch_size)

    def detect_formulas(self, rgb: np.ndarray) -> list[FormulaBox]:
        return list(detect_formula_boxes(rgb, self.formula_det_dir, self.provider_info))

    def detect_text(self, bgr: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """``(points, score)`` per text box: the corners as a float32 (4, 2) array."""
        boxes, scores = detect_text_boxes(bgr, self.text_det_dir, self.provider_info)
        return [(np.asarray(p, dtype=np.float32).reshape(4, 2).copy(), float(s)) for p, s in zip(boxes, scores, strict=False)]
