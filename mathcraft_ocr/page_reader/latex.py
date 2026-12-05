"""LaTeX quality flags of recognised formulas (upstream ``latex_quality``), attached to blocks as
``confidence_flags``; the severe ones make the readers prefer a fallback recognition."""

from __future__ import annotations

from ..latex_quality import SEVERE_LATEX_QUALITY_FLAGS
from ..latex_quality import latex_quality_flags as _flags


def latex_quality_flags(text: str) -> list[str]:
    """The flags that apply to a formula reading, sorted by name."""
    return list(_flags(text))


def severe_latex_quality_flags(text: str) -> set[str]:
    """The flags that make upstream prefer a fallback recognition."""
    return set(_flags(text)) & SEVERE_LATEX_QUALITY_FLAGS
