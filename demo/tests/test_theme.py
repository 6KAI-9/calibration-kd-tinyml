"""The Option B theme: CSS survives Markdown, fonts are local, colours keep their roles."""

from __future__ import annotations

from demo import theme


def test_css_block_has_no_blank_line_that_would_end_the_html_block() -> None:
    block = theme.css_block()
    assert "\n\n" not in block and "/*" not in block
    assert block.rstrip().endswith("</style>") and ".readout" in block


def test_the_font_is_geist_served_locally_so_the_demo_works_offline() -> None:
    block = theme.css_block()
    assert "googleapis" not in block and "gstatic" not in block
    assert "font-family: 'Geist'" in block
    for name in ("geist-latin.woff2", "geist-latin-ext.woff2"):
        assert f"app/static/fonts/{name}" in block
        assert (theme.STATIC / "fonts" / name).stat().st_size > 10_000


def test_css_never_restyles_streamlit_icon_glyphs() -> None:
    """A broad font override turns icon ligatures into text ('keyboard_double_arrow_left')."""
    block = theme.css_block()
    assert '[class*="st-"]' not in block and "* {" not in block.replace("*{", "* {")


def test_option_b_palette_midnight_cobalt_lime() -> None:
    assert theme.INK == "#000000" and theme.PANEL == "#181818"
    assert theme.COBALT == "#2e5bff" and theme.LIME == "#c6ff3d"
    block = theme.css_block()
    assert theme.COBALT in block and theme.LIME in block


def test_motion_respects_reduced_motion() -> None:
    block = theme.css_block()
    assert "prefers-reduced-motion: reduce" in block
    assert "cubic-bezier(.22,1,.36,1)" in block


def test_every_demo_model_has_a_distinct_colour() -> None:
    assert len(set(theme.COLORS.values())) == len(theme.COLORS)
