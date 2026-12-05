"""LaTeX quality flags."""

from mathcraft_ocr.page_reader.latex import (
    latex_quality_flags,
    severe_latex_quality_flags,
)


def test_flags():
    assert latex_quality_flags("a = b") == []
    assert latex_quality_flags("a = = b") == ["duplicate_relation"]
    assert latex_quality_flags("a \\= = b") == []
    assert latex_quality_flags("{ a") == ["unbalanced_group"]
    assert latex_quality_flags("\\{ a") == []
    assert latex_quality_flags("\\begin{cases} a \\end{array}") == ["mismatched_environment"]
    assert latex_quality_flags("\\begin { cases } a \\end{cases}") == []
    assert latex_quality_flags("\\left( a") == ["unbalanced_left_right"]
    assert latex_quality_flags("\\leftarrow a") == []
    assert latex_quality_flags("x x x x x x x x") == ["repeated_token_run"]
    assert latex_quality_flags(" ".join(["\\quad", "a"] * 18)) == ["excessive_repeated_token"]
    assert severe_latex_quality_flags("{ a = = b \\left(") == {"duplicate_relation", "unbalanced_group"}


def test_number_tokens():
    # 一 is no digit: eight of them are eight separate tokens, so one repeated token run
    assert latex_quality_flags("一" * 8) == ["repeated_token_run"]
    # digits of other scripts join into one token
    assert latex_quality_flags("١٢٣") == []
