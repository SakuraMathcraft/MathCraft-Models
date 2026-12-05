"""The page reader's block and box types."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

# Four corner points TL, TR, BR, BL as (x, y) floats; (width, height).
Box4 = tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]
Size = tuple[int, int]


def box_xyxy(box: Box4) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in box], [p[1] for p in box]
    return min(xs), min(ys), max(xs), max(ys)


def box_to_json(box: Box4) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in box]


@dataclass
class Block:
    """One recognised piece of the page: ``kind`` is ``text``, ``embedding``, ``isolated`` or
    ``formula``; ``role`` (set by layout) is ``paragraph``, ``formula``, ``formula_label`` or
    ``formula_anchor``. Empty strings and ``None`` are unset."""

    kind: str
    bbox: Box4
    text: str
    score: float
    source: str = ""
    page_index: int | None = None
    image_size: Size | None = None
    line_id: int | None = None
    reading_order: int | None = None
    is_display: bool | None = None
    role: str = ""
    column: int | None = None
    confidence_flags: list[str] = field(default_factory=list)
    markdown_text: str = ""

    def copy(self) -> Block:
        return replace(self, confidence_flags=list(self.confidence_flags))

    def to_json(self) -> dict:
        out: dict = {"kind": self.kind, "box": box_to_json(self.bbox), "text": self.text, "score": self.score}
        optional = {
            "source": self.source,
            "page_index": self.page_index,
            "image_size": list(self.image_size) if self.image_size is not None else None,
            "line_id": self.line_id,
            "reading_order": self.reading_order,
            "is_display": self.is_display,
            "role": self.role,
            "column": self.column,
            "markdown_text": self.markdown_text,
            "confidence_flags": list(self.confidence_flags),
        }
        out.update((k, v) for k, v in optional.items() if v is not None and v != "" and v != [])
        return out


@dataclass(frozen=True)
class Region:
    """A recognised text segment, listed before conflict resolution."""

    bbox: Box4
    text: str
    score: float

    def to_json(self) -> dict:
        return {"box": box_to_json(self.bbox), "text": self.text, "score": self.score}
