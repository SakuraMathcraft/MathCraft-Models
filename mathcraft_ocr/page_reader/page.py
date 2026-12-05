"""The page as Markdown (the engine's one writer of the page's text).

Every line is cleaned first (:func:`peel_text`): text the formula model wrote into an inline formula at
its start or end (``\\text{价} x``, ``x = 1 \\text{，}``) is moved out of it, and an inline formula of
text only becomes text. A display formula stays whole. Then the printed lines are joined into
paragraphs (:func:`paragraphs`) and written as Markdown (:func:`markdown`). The OCR service builds its
rows from the same :func:`paragraphs`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from string import ascii_letters

from . import layout
from .blocks import Block
from .cjk import is_ideograph
from .equation_numbers import split_equation_number, with_equation_number
from .rules import group_end


def is_formula_block(b: Block) -> bool:
    """Blocks that hold LaTeX: recognised by the formula model, or typed as a formula by the layout."""
    return b.source in ("formula_rec", "formula_fallback") or b.kind in ("isolated", "embedding", "formula")


# One part of a cleaned line: a text block, an inline formula, or a display formula with its number.


@dataclass
class Text:
    text: str


@dataclass
class Inline:
    latex: str


@dataclass
class Display:
    latex: str
    number: str | None


Part = Text | Inline | Display


def display_latex(latex: str, number: str | None, keep_numbers: bool) -> str:
    """A display formula's LaTeX: its number as ``\\tag{..}`` on a line of its own when numbers are kept."""
    return with_equation_number(latex, number) if number is not None and keep_numbers else latex


def _line_parts(line: list[Block]) -> list[Part]:
    """A line of :func:`layout.merged_text_lines` as parts. A display formula stays whole; an inline
    formula's text at its edges is moved out (:func:`peel_text`) and joins the text beside it. Other
    formula blocks count as inline formulas; other text blocks stay parts of their own."""
    parts: list[Part] = []
    # the last part is text moved out of a formula: the next text joins it
    glue = False
    for b in line:
        text = b.text.strip()
        if not text:
            continue
        if b.is_display is True or b.kind == "isolated":
            parts.append(Display(*split_equation_number(text)))
            glue = False
        elif b.kind == "embedding" or (is_formula_block(b) and b.kind != "text"):
            before, core, after = peel_text(text)
            if before is not None:
                _join_text(parts, before)
            glue = before is not None and not core
            if core:
                parts.append(Inline(core))
            if after is not None:
                parts.append(Text(after))
                glue = True
        elif glue:
            _join_text(parts, text)
            glue = False
        else:
            parts.append(Text(text))
    return parts


def _join_text(parts: list[Part], text: str) -> None:
    """Appends text to the last part when it is text (a space only where :func:`needs_space` wants one)."""
    if parts and isinstance(parts[-1], Text):
        run = parts[-1].text
        parts[-1].text = run + (" " if needs_space(run[-1:], text[:1]) else "") + text
    else:
        parts.append(Text(text))


@dataclass
class _PageLine:
    """A printed line for :func:`paragraphs`: its parts and where it sits."""

    parts: list[Part]
    x1: float
    y1: float
    x2: float
    y2: float
    column: int | None
    display: bool


def paragraphs(blocks: list[Block]) -> list[list[Part]]:
    """The cleaned lines joined into paragraphs, as OCR tools do it from the layout: a line continues on
    the next one when both are lines of text (no display formula) in the same column, the next sits
    right below at the usual line spacing (at most 0.8 of a line's height between them), the line
    reached the column's right edge (it was wrapped: within 2.5 line heights, 4 for a line of Latin
    text, which wraps whole words), and the next is not indented against it (a first-line indent starts
    a paragraph; after the first line of a list item its lines may start up to the marker's width
    further right, a hanging indent) and does not start a list item (``(1)``, ``1.``, ``(a)``, ``①``,
    ``一、``). Joined like the text of a line (no space between CJK), a word hyphenated at the line's end
    made whole again."""
    lines: list[_PageLine] = []
    for line in layout.merged_text_lines(blocks):
        r = [layout.box_to_xyxy(b.bbox) for b in line]
        parts = _line_parts(line)
        display = any(isinstance(p, Display) for p in parts)
        x1, y1 = min(v[0] for v in r), min(v[1] for v in r)
        lines.append(_PageLine(parts, x1, y1, max(v[2] for v in r), max(v[3] for v in r), line[0].column, display))
    heights = sorted(ln.y2 - ln.y1 for ln in lines if not ln.display)
    h = heights[len(heights) // 2] if heights else 0.0
    right: dict[int | None, float] = {}
    for ln in lines:
        if not ln.display:
            right[ln.column] = max(right.get(ln.column, ln.x2), ln.x2)
    out: list[list[Part]] = []
    last = None
    for line in lines:
        if last is not None and _continues(last, line, h, right.get(line.column, 0.0)):
            _join_paragraph(out[-1], line.parts)
        else:
            out.append([replace(p) for p in line.parts])
        last = None if line.display else line
    for paragraph in out:
        _match_brackets(paragraph)
    return out


def _match_brackets(paragraph: list[Part]) -> None:
    """A round bracket pair whose two sides differ in width (``（…)``, ``(…）``: the text model reads each
    alone) takes one width: full-width when it encloses Chinese, half-width otherwise (``式 (3.29)``).
    Pairs are matched over the paragraph's text, inline formulas between them skipped."""
    # (part, char offset, opening, full-width) of every round bracket in the text parts, in order
    marks = [
        (k, i, c in "(（", c in "（）")
        for k, part in enumerate(paragraph)
        if isinstance(part, Text)
        for i, c in enumerate(part.text)
        if c in "(（)）"
    ]
    open_: list[tuple[int, int, bool, bool]] = []
    fix: list[tuple[int, int, str]] = []
    for k, i, opening, full in marks:
        if opening:
            open_.append((k, i, opening, full))
            continue
        if not open_:
            continue
        ok, oi, _, ofull = open_.pop()
        if ofull == full:
            continue
        # the text between the two brackets (inline formulas skipped)
        inside = "".join(
            paragraph[p].text[oi + 1 if p == ok else 0 : i if p == k else None]
            for p in range(ok, k + 1)
            if isinstance(paragraph[p], Text)
        )
        chinese = any(is_ideograph(c) for c in inside)
        fix += [(ok, oi, "（" if chinese else "("), (k, i, "）" if chinese else ")")]
    # replaced from the end, so earlier offsets stay valid
    for k, i, c in sorted(fix, reverse=True):
        paragraph[k].text = paragraph[k].text[:i] + c + paragraph[k].text[i + 1 :]


def _continues(a: _PageLine, b: _PageLine, h: float, right: float) -> bool:
    """Whether printed line ``b`` continues line ``a``'s paragraph (see :func:`paragraphs`)."""
    if a.display or b.display or a.column != b.column or h <= 0.0:
        return False
    gap = b.y1 - a.y2
    if gap < -0.5 * h or gap > 0.8 * h:
        return False
    latin = not any(isinstance(p, Text) and any(is_cjk(c) for c in p.text) for p in a.parts)
    slack = (4.0 if latin else 2.5) * h
    # after a list item's first line its lines start under the item's text, up to a marker's width further right
    hanging = bool(a.parts) and isinstance(a.parts[0], Text) and _starts_new_item(a.parts[0].text)
    if a.x2 < right - slack or b.x1 > a.x1 + (4.0 if hanging else 1.0) * h:
        return False
    return not (bool(b.parts) and isinstance(b.parts[0], Text) and _starts_new_item(b.parts[0].text))


_ITEM_RE = re.compile(
    r"\s*(?:[(（]?\d{1,2}[)）.、．]|[(（]?[a-zA-Z][)）]|[(（][一二三四五六七八九十]{1,3}[)）]|[①-⑳]|[一二三四五六七八九十]{1,3}[、．])"
)


def _starts_new_item(text: str) -> bool:
    """A line that starts a list item: ``(1)`` ``1.`` ``1、`` ``(a)`` ``a)`` ``（一）`` ``①`` ``一、``."""
    return _ITEM_RE.match(text) is not None


def _join_paragraph(paragraph: list[Part], nxt: list[Part]) -> None:
    """Appends the next printed line to a paragraph: text meeting text joins as in a line (a space only
    where :func:`needs_space` wants one), a word hyphenated at the line's end becomes whole."""
    rest = [replace(p) for p in nxt]
    if paragraph and isinstance(paragraph[-1], Text) and nxt and isinstance(nxt[0], Text):
        run, first = paragraph[-1].text, nxt[0].text
        if run.endswith("-") and len(run) >= 2 and run[-2] in ascii_letters and "a" <= first[:1] <= "z":
            run = run[:-1]
        elif needs_space(run[-1:], first[:1]):
            run += " "
        paragraph[-1].text = run + first
        rest = rest[1:]
    paragraph.extend(rest)


def _space_between(a: Part | None, b: Part) -> bool:
    if isinstance(a, Text) and isinstance(b, Text):
        return needs_space(a.text[-1:], b.text[:1])
    if isinstance(a, Text) and isinstance(b, Inline):
        return space_before_formula(a.text)
    if isinstance(a, Inline):
        return isinstance(b, Inline) or (isinstance(b, Text) and space_after_formula(b.text))
    return False


def markdown(paragraphs: list[list[Part]], keep_numbers: bool) -> str:
    """The paragraphs as Markdown: a paragraph's parts joined as the rows join them (a space beside an
    inline formula only where :func:`space_before_formula` / :func:`space_after_formula` want one,
    between texts where :func:`needs_space` does, between two formulas always), inline formulas as
    ``$...$``, a display formula as ``$$`` lines of its own (the text beside it on the lines before and
    after, the paragraph set off by blank lines), its number as ``\\tag`` when numbers are kept."""
    line_texts: list[str] = []
    for paragraph in paragraphs:
        joined: list[str] = []
        for k, part in enumerate(paragraph):
            if _space_between(paragraph[k - 1] if k > 0 else None, part):
                joined.append(" ")
            if isinstance(part, Text):
                joined.append(part.text)
            elif isinstance(part, Inline):
                joined.append("$" + part.latex + "$")
            else:
                joined.append(f"\n$$\n{display_latex(part.latex, part.number, keep_numbers)}\n$$\n")
        merged = "".join(joined).strip()
        if merged and any(isinstance(p, Display) for p in paragraph):
            line_texts.append("\n" + "\n".join(ln.strip() for ln in merged.split("\n")) + "\n")
        elif merged:
            line_texts.append(merged)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line_texts)).strip()


# ------------------------------------------------------------------------------------------------
# Peeling text out of formulas
# ------------------------------------------------------------------------------------------------

_COMMAND_RE = re.compile(r"\\([A-Za-z]+)")
_TEXT_GROUP_RE = re.compile(r" *\{")


def _top_level_units(latex: str) -> list[tuple]:
    """The formula's top-level units: ("text", start, end, content), ("space", start, end) or ("other",
    start, end), as character offsets."""
    s = latex
    n = len(s)
    units: list[tuple] = []
    i = 0
    while i < n:
        c = s[i]
        m = _COMMAND_RE.match(s, i)
        if c in " \t\n\x0c\r~":
            units.append(("space", i, i + 1))
            i += 1
        elif m is not None:
            g = _TEXT_GROUP_RE.match(s, m.end()) if m[1] in ("text", "textrm", "textnormal", "mbox") else None
            end = group_end(s, g.end() - 1) if g is not None else None
            if end is not None:
                units.append(("text", i, end, s[g.end() : end - 1]))
                i = end
                continue
            space = m[1] in ("quad", "qquad", "enspace", "enskip", "thinspace")
            units.append(("space" if space else "other", i, m.end()))
            i = m.end()
        elif c == "\\" and i + 1 < n:
            units.append(("space" if s[i + 1] in ",;:! " else "other", i, i + 2))
            i += 2
        elif c == "{":
            end = group_end(s, i) or n
            units.append(("other", i, end))
            i = end
        else:
            units.append(("other", i, i + 1))
            i += 1
    return units


def _unescape_text(text: str) -> str:
    """Text that has left a formula: ``\\text`` escapes undone (``escape_text`` in reverse), ``~`` a space."""
    out = text.replace("\\textbackslash{}", "\x00").replace("\\textasciicircum{}", "^").replace("\\textasciitilde{}", "~")
    for c in "{}$&#_%":
        out = out.replace("\\" + c, c)
    return out.replace("\\ ", " ").replace("~", " ").replace("\x00", "\\")


def peel_text(latex: str) -> tuple[str | None, str, str | None]:
    """A formula's leading and trailing ``\\text{..}`` (with the spacing around them) moved out: (text
    before, the formula left, text after). A formula of text only is all text (the formula left
    empty). Kept in the formula: text between two pieces of math, text a script attaches to
    (``\\text{a}^{2}``, ``x^\\text{a}``), and everything inside groups and environments."""
    units = _top_level_units(latex)

    def texts(rng):
        joined = [t for u in rng if u[0] == "text" and (t := _unescape_text(u[3]).strip())]
        return " ".join(joined) if joined else None

    # leading: texts and spacing up to the first other unit, unless a script follows the last text
    first = next((k for k, u in enumerate(units) if u[0] == "other"), len(units))
    if first < len(units) and latex[units[first][1] : units[first][2]].startswith(("^", "_", "'")):
        first = 0
    last = max((k + 1 for k, u in enumerate(units) if u[0] == "other"), default=first)
    last = max(last, first)
    if first < last < len(units) and latex[: units[last - 1][2]].rstrip().endswith(("^", "_")):
        last = len(units)
    before, after = texts(units[:first]), texts(units[last:])
    if before is None and after is None:
        return None, latex.strip(), None
    core = latex[units[first][1] : units[last - 1][2]].strip() if first < last else ""
    return before, core, after


_CJK = ((0x2E80, 0x9FFF), (0xA960, 0xA97F), (0xAC00, 0xD7FF), (0xF900, 0xFAFF), (0xFE10, 0xFE1F), (0xFE30, 0xFE4F),
        (0xFF00, 0xFFEF), (0x20000, 0x3FFFF))  # fmt: skip


def is_cjk(c: str) -> bool:
    """CJK scripts and full-width forms: no spaces between them and math or other text."""
    return any(lo <= ord(c) <= hi for lo, hi in _CJK)


def space_before_formula(text: str) -> bool:
    """Text before an inline formula ends with a space unless it ends in CJK or an opening bracket."""
    return bool(text) and not text[-1].isspace() and not is_cjk(text[-1]) and text[-1] not in "([{/-"


def space_after_formula(text: str) -> bool:
    """Text after an inline formula starts with a space unless it starts with CJK or punctuation that
    attaches to the left."""
    return bool(text) and not text[0].isspace() and not is_cjk(text[0]) and text[0] not in ".,;:!?)]}%'/-"


def needs_space(left: str | None, right: str | None) -> bool:
    """A space between two texts: neither side is empty, a space or CJK."""
    return bool(left) and bool(right) and not any(c.isspace() or is_cjk(c) for c in (left, right))
