"""The stage theme: CSS survives Markdown, and model colours keep their fixed slots."""

from __future__ import annotations

from demo import theme


def test_css_block_has_no_blank_line_that_would_end_the_html_block() -> None:
    block = theme.css_block()
    assert "\n\n" not in block and "/*" not in block
    assert block.rstrip().endswith("</style>") and ".readout" in block


def test_every_demo_model_has_a_distinct_colour() -> None:
    assert len(set(theme.COLORS.values())) == len(theme.COLORS)
