"""The page reader: a reading of a capture (text, inline and display formulas, equation
numbers, Chinese inside formulas) as Markdown, on the package's models. An alternative to the mixed
pipeline, used through :meth:`mathcraft_ocr.runtime.MathCraftRuntime.recognize_page`."""

from __future__ import annotations

__all__ = ["Block", "PageReader", "PageResult", "Region", "open_page_reader"]


def open_page_reader(model_dirs, provider_info, *, min_text_score: float = 0.45, batch_size: int | None = None):
    """A reader with the four models loaded (``model_dirs`` keyed by the model ids)."""
    from .models import BATCH_SIZE, Models
    from .reader import PageReader

    return PageReader(
        Models(model_dirs, provider_info, batch_size=batch_size or BATCH_SIZE),
        min_text_score=min_text_score,
        provider=provider_info.active_provider or "",
    )


def __getattr__(name: str):
    if name in ("Block", "Region"):
        from . import blocks

        return getattr(blocks, name)
    if name in ("PageReader", "PageResult"):
        from . import reader

        return getattr(reader, name)
    raise AttributeError(name)
