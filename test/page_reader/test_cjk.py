"""The Rust `cjk.rs` unit tests."""

from mathcraft_ocr.page_reader.cjk import Glyph, Region, assign, reading_order, substitute_with


def placed(text: str, x1: int, y1: int) -> Region:
    return Region(x1, y1, x1 + 10, y1 + 10, text)


def region(text: str) -> Region:
    return Region(0, 0, 10, 10, text)


def substitute(latex: str, regions: list[Region], glyph: Glyph):
    """`substitute_with` with every region painted in one shape."""
    return substitute_with(latex, regions, [glyph] * len(regions))


def test_placeholders_matched_by_place():
    # \int_{t_初}^{t_末} F_合: regions in page reading order (upper limit first)
    r = [placed("末", 20, 0), placed("合", 60, 40), placed("初", 20, 80)]
    g = assign(3, 0)
    assert (
        substitute_with(r"\int _ { t _ { \star } } ^ { t _ { \star } } F _ { \star }", r, g)
        == r"\int _ { t _ { \text{初} } } ^ { t _ { \text{末} } } F _ { \text{合} }"
    )
    # C_总 = {cases: 并联 / 串联}: the raised first row comes first in page order
    r = [placed("并联", 200, 0), placed("总", 10, 50), placed("串联", 200, 90)]
    assert (
        substitute_with(r"C _ { \star } = \begin{cases} a, & \star \star, \\ b, & \star \star, \end{cases}", r, g)
        == r"C _ { \text{总} } = \begin{cases} a, & \text{并联}, \\ b, & \text{串联}, \end{cases}"
    )
    # cases rows with first cells of different widths: the text column is aligned on the page
    r = [placed("上升", 120, 0), placed("到达", 121, 30), placed("下落", 119, 60)]
    assert (
        substitute_with(
            r"v = \begin{cases} v _ { 0 } - g t, & \star \star, \\ 0, & \star \star, \\ - g ( t - t _ { 1 } ), & \star \star. \end{cases}",
            r,
            g,
        )
        == r"v = \begin{cases} v _ { 0 } - g t, & \text{上升}, \\ 0, & \text{到达}, \\ - g ( t - t _ { 1 } ), & \text{下落}. \end{cases}"
    )


def test_shapes_tell_regions_apart():
    r = [region("初"), region("末"), region("合")]
    assert (
        substitute_with(r"\int _ { t _ { \star } } ^ { t _ { \star } } F _ { \star }", r, assign(3, 0))
        == r"\int _ { t _ { \text{初} } } ^ { t _ { \text{末} } } F _ { \text{合} }"
    )
    g = [Glyph.Square, Glyph.Star, Glyph.Square]
    assert (
        substitute_with(r"\int _ { t _ { \square } } ^ { t _ { \star } } F _ { \square }", r, g)
        == r"\int _ { t _ { \text{初} } } ^ { t _ { \text{末} } } F _ { \text{合} }"
    )


def test_groups_become_text():
    r = [region("当"), region("时")]
    assert substitute(r"\star x \geq 0 \ \star,", r, Glyph.Star) == r"\text{当} x \geq 0 \ \text{时},"
    r = [region("路程"), region("时间")]
    assert (
        substitute(r"v = \frac { \star \star } { \star \star }", r, Glyph.Star)
        == r"v = \frac { \text{路程} } { \text{时间} }"
    )
    assert substitute(r"W _ { \square } = Q", [region("内")], Glyph.Square) == r"W _ { \text{内} } = Q"
    # strokes left at a painted edge, read as dotless letters, go; \in stays
    assert substitute(r"P ( \star \star \i ) \in A", [region("命中")], Glyph.Star) == r"P ( \text{命中} ) \in A"


def test_characters_handed_out_when_groups_differ():
    r = [region("总价"), region("单价"), region("数量")]
    assert substitute(r"\star \star = \star \star \star \star", r, Glyph.Star) == r"\text{总价} = \text{单价} \text{数量}"
    assert substitute(r"\star = \star", r, Glyph.Star) is None


def test_reading_order_cases_and_fraction():
    def r(x1, y1, x2, y2, t):
        return Region(x1, y1, x2, y2, t)

    # cases rows: row by row
    got = reading_order([r(153, 59, 171, 80, "c"), r(237, 25, 257, 47, "b"), r(153, 26, 171, 47, "a"), r(237, 58, 257, 80, "d")])
    assert "".join(x.text for x in got) == "abcd"
    # numerator before denominator, even when the denominator starts further left
    got = reading_order([r(18, 28, 61, 49, "a"), r(61, 50, 106, 71, "c"), r(62, 19, 106, 40, "b")])
    assert "".join(x.text for x in got) == "abc"
    # a superscript joins its line
    got = reading_order([r(60, 18, 90, 32, "b"), r(18, 28, 40, 49, "a")])
    assert "".join(x.text for x in got) == "ab"
