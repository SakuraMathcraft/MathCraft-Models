"""Clean-ups of formula readings (LaTeX the editors reject or that does not compile, and the
recogniser's habits), and the lone-script rule for inline readings."""

from __future__ import annotations

import re
from string import ascii_letters

_SWITCHES = {"cal": "\\mathcal", "bf": "\\mathbf", "it": "\\mathit", "rm": "\\mathrm", "sf": "\\mathsf", "tt": "\\mathtt"}
_SWITCH_RE = re.compile(r" *\\([A-Za-z]*)")


def group_end(s: str, open_: int) -> int | None:
    """The end (exclusive) of the brace group opening at ``open_``, escapes skipped."""
    depth = 0
    i = open_
    while i < len(s):
        c = s[i]
        if c == "\\":
            i += 1
        elif c == "{":
            depth += 1
        elif c == "}":
            if depth == 0:
                return None
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def modern_font_commands(latex: str) -> str:
    """Old-style font switches as the formula model writes them (``{ \\cal L }``, ``{ \\bf x }``) become
    the commands every LaTeX renderer knows (``\\mathcal{L}``, ``\\mathbf{x}``): a switch that opens a
    brace group turns the group into the command's argument. Other text is kept as it is."""
    out: list[str] = []
    i = 0
    while i < len(latex):
        m = _SWITCH_RE.match(latex, i + 1) if latex[i] == "{" and (i == 0 or latex[i - 1] != "\\") else None
        end = group_end(latex, i) if m and m.group(1) in _SWITCHES else None
        if end is None:
            out.append(latex[i])
            i += 1
            continue
        # a group that is an argument stays a group: after a script sign, after another argument
        # (``\frac { a } { \bf p }``) or after a command (``\frac { \bf p }``, ``\hat``)
        before = "".join(out).rstrip()
        body = f"{_SWITCHES[m.group(1)]} {{ {modern_font_commands(latex[m.end() : end - 1].strip())} }}"
        script = before.endswith(("^", "_", "}")) or _ends_with_control_word(before)
        out.append(f"{{ {body} }}" if script else body)
        i = end
    return "".join(out)


_TAKES_ARGUMENT = frozenset(
    (
        "frac", "dfrac", "tfrac", "cfrac", "binom", "sqrt", "hat", "bar", "vec", "tilde", "dot", "ddot", "dddot",
        "check", "breve", "acute", "grave", "mathring", "widehat", "widetilde", "overline", "underline",
        "overrightarrow", "overleftarrow", "overbrace", "underbrace", "text", "mathrm", "mathbf", "mathit",
        "mathsf", "mathtt", "mathcal", "mathbb", "boldsymbol", "bm", "operatorname", "overset", "underset",
        "stackrel", "xrightarrow", "xleftarrow", "boxed",
    )
)  # fmt: skip


def _ends_with_control_word(s: str) -> bool:
    """Whether ``s`` ends with a command that takes an argument (``\\frac``, ``\\hat``, ``\\sqrt``, ...)."""
    t = s.rstrip(ascii_letters)
    return t.endswith("\\") and not t.endswith("\\\\") and s[len(t) :] in _TAKES_ARGUMENT


def tidy_latex(latex: str) -> str:
    """The clean-ups every formula reading gets: modern font commands, braced accent arguments, legacy
    font switches, plain dotless letters and full stops, trailing thin-space commas."""
    s = modern_font_commands(latex)
    s = brace_accent_arguments(s)
    s = legacy_font_switches(s)
    s = plain_dotless_letters(s)
    s = plain_full_stops(s)
    return trailing_thin_space_commas(s)


_CAL_RE = re.compile(r"\\cal\s+([A-Za-z])\b")
_BOLD_RE = re.compile(r"\\(?:mathrm|text)\s*\{\s*\\boldmath\s*(?:~\s*)?([A-Za-z0-9]|\\[A-Za-z]+)\s*(?:~\s*)?\}")


def legacy_font_switches(latex: str) -> str:
    """Old font switches the model writes for one letter: ``\\cal S`` (in LaTeX the switch would run to
    the end of the group, making every later letter calligraphic) becomes ``\\mathcal{S}``;
    ``\\mathrm { \\boldmath ~ k ~ }`` (``\\boldmath`` is not allowed in math) becomes ``\\mathbf{k}``."""
    s = _CAL_RE.sub(r"\\mathcal{\1}", latex)
    return _BOLD_RE.sub(lambda m: ("\\boldsymbol{" if m[1].startswith("\\") else "\\mathbf{") + m[1] + "}", s)


_THIN_RE = re.compile(r"(?<!\\)\\,(?=[ }\n]*(?:\Z|\\\\|\\end|&|\\tag))")


def trailing_thin_space_commas(latex: str) -> str:
    """A thin space ``\\,`` at the very end of a cell, a row or the formula (only closing braces before
    ``&``, ``\\\\``, ``\\end`` or the end): spacing there draws nothing, it is the comma the recogniser saw
    (``\\text{（均匀分布）} \\, }`` at a cases row end)."""
    return _THIN_RE.sub(",", latex)


# (not the second backslash of a row break ``\\``)
_STOP_RE = re.compile(r"(^|[^\\])\\\.([^A-Za-z{]|\Z)")


def plain_full_stops(latex: str) -> str:
    """``\\.`` not followed by a letter or a brace (a text-mode dot accent, an error in math): the full
    stop the recogniser meant (``\\text{下落阶段} \\.`` at a row end)."""
    return _STOP_RE.sub(r"\1.\2", latex)


_DOTLESS_RE = re.compile(
    r"(\\(?:hat|vec|bar|tilde|dot|ddot|check|breve|acute|grave|widehat|widetilde)\s*\{?\s*)?\\([ij])(?:math)?\b"
)


def plain_dotless_letters(latex: str) -> str:
    """``\\imath`` and ``\\jmath`` (dotless i and j) as plain ``i`` and ``j``: the recogniser writes them
    for an ordinary italic i or j now and then, and a formula wants the dotless letters only under an
    accent, where they are kept."""
    return _DOTLESS_RE.sub(lambda m: f"{m[1]}\\{m[2]}math" if m[1] is not None else m[2], latex)


_ACCENT_RE = re.compile(
    r"\\(hat|bar|vec|tilde|dot|ddot|dddot|check|breve|acute|grave|mathring|widehat|widetilde|overline|underline"
    r"|overrightarrow|overleftarrow)\s+(\\(?:mathbf|mathrm|mathit|mathsf|mathtt|mathcal|mathbb|mathfrak|mathscr"
    r"|boldsymbol|bm)\s*\{[^{}]*\})"
)


def brace_accent_arguments(latex: str) -> str:
    """An accent written straight before a font command (``\\hat \\mathbf { r }``): in LaTeX the accent
    would take ``\\mathbf`` alone, and the editors reject it; the font command and its argument get
    braces (``\\hat { \\mathbf { r } }``)."""
    return _ACCENT_RE.sub(r"\\\1 { \2 }", latex)


def lone_script_argument(latex: str) -> str | None:
    """An inline formula that is only a script without a base (``^ { h }``, ``^ \\mathrm { a }``): the
    model's reading of a lone italic letter in running text. Returns the letter part, or None."""
    t = latex.strip()
    # an empty base group in front (``{ } ^ { a }``) changes nothing
    if t.startswith("{") and t[1:].lstrip().startswith("}"):
        t = t[1:].lstrip()[1:].lstrip()
    if not t.startswith(("^", "_")):
        return None
    rest = t[1:].strip()
    inner = rest[1:-1].strip() if rest.startswith("{") and rest[1:].endswith("}") else rest
    if not inner or (any(ch in inner for ch in "^_{}") and not inner.startswith("\\math")):
        return None
    # spacing around a lone digit (``^ { 4 ~ }``) is no part of it
    words = [w for w in inner.split() if w not in ("~", "\\,", "\\;", "\\:", "\\!")]
    inner = " ".join(words)
    # letters/digits (spaced as the model writes them), or one \mathxx { .. } / \command
    simple = all(ch.isascii() and ch.isalnum() for w in words for ch in w)
    command = inner.startswith("\\") and "\\" not in inner[1:]
    return inner if words and (simple or command) else None
