"""Tests ported from the reference's ``rules.rs``."""

from mathcraft_ocr.page_reader.rules import (
    brace_accent_arguments,
    legacy_font_switches,
    lone_script_argument,
    modern_font_commands,
    plain_dotless_letters,
    plain_full_stops,
    trailing_thin_space_commas,
)


def test_dotless_letters_plain_unless_accented():
    assert plain_dotless_letters(r"e ^ { - \imath k x } + \jmath") == r"e ^ { - i k x } + j"
    assert plain_dotless_letters(r"\hat { \imath }") == r"\hat { \imath }"
    assert plain_dotless_letters(r"\sum _ { \i } x _ { \i } \in \iota") == r"\sum _ { i } x _ { i } \in \iota"
    assert legacy_font_switches(r"\cal S _ { N } = \beta \cal H }") == r"\mathcal{S} _ { N } = \beta \mathcal{H} }"
    assert (
        legacy_font_switches(r"u ( \mathrm { \boldmath ~ k ~ } ) + \mathrm { \boldmath ~ \alpha ~ }")
        == r"u ( \mathbf{k} ) + \boldsymbol{\alpha}"
    )


def test_font_switches_become_commands():
    assert modern_font_commands(r"{ \cal L } = \bar { \psi } { \bf E }") == r"\mathcal { L } = \bar { \psi } { \mathbf { E } }"
    assert modern_font_commands(r"E _ { \bf p }") == r"E _ { \mathbf { p } }"
    assert modern_font_commands(r"\frac { 1 } { \bf p }") == r"\frac { 1 } { \mathbf { p } }"
    assert modern_font_commands(r"\{ \bf x \} {\boldsymbol v} {\calX}") == r"\{ \bf x \} {\boldsymbol v} {\calX}"


def test_stops_and_commas():
    assert plain_full_stops(r"x \. \\ y \.") == r"x . \\ y ."
    assert plain_full_stops(r"\.{a} \.b") == r"\.{a} \.b"
    assert plain_full_stops(r"a \\. b") == r"a \\. b"
    assert trailing_thin_space_commas(r"{ a \, } \\ { b \, } \end{cases}") == r"{ a , } \\ { b , } \end{cases}"
    assert trailing_thin_space_commas(r"a \, b \\, c") == r"a \, b \\, c"
    assert trailing_thin_space_commas(r"x = 1 \,") == r"x = 1 ,"


def test_accents_over_font_commands():
    assert (
        brace_accent_arguments(r"\hat \mathbf { r }, \vec \boldsymbol { p }")
        == r"\hat { \mathbf { r } }, \vec { \boldsymbol { p } }"
    )
    assert brace_accent_arguments(r"\hat { \mathbf { r } } + \hat x") == r"\hat { \mathbf { r } } + \hat x"


def test_lone_scripts():
    assert lone_script_argument("^ { h }") == "h"
    assert lone_script_argument(r"^ \mathrm { a }") == r"\mathrm { a }"
    assert lone_script_argument("^ { 6 3 }") == "6 3"
    assert lone_script_argument("^ { 4 ~ }") == "4"
    assert lone_script_argument("{ } ^ { a }") == "a"
    assert lone_script_argument("{ x } ^ { a }") is None
    assert lone_script_argument("^ { ~ 2 }") == "2"
    assert lone_script_argument("x ^ { 2 }") is None
    assert lone_script_argument("^ { a ^ { 2 } }") is None


def test_word_boundary():
    assert legacy_font_switches("\\cal Sx") == "\\cal Sx"
    assert plain_dotless_letters("\\imathé") == "\\imathé"
