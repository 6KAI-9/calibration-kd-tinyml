"""Stage theme for a projector: night-lens ink, sodium-lamp accent, one type family (Archivo).

The model colours are the dataviz reference palette's *dark* column, validated against PANEL
(``validate_palette.js --mode dark --surface #16263D``: all checks pass). The accent is for chrome
only (viewfinder brackets, step numerals) and never encodes a model.
"""

from __future__ import annotations

from typing import Any

INK = "#0d1726"
PANEL = "#16263d"
LINE = "#2a3f5e"
TEXT = "#edf2f8"
MUTED = "#9aaac0"
SODIUM = "#f2b33d"

# Fixed slot per model, never cycled (dark steps of the validated reference palette).
COLORS = {
    "teacher_a": "#3987e5", "baseline_fp32": "#d95926", "baseline_int8": "#199e70",
    "c1_fp32": "#c98500", "c1_int8": "#d55181", "teacher_b": "#008300",
    "c3_fp32": "#9085e9", "c3_int8": "#e66767",
}  # fmt: skip

FONT = "Archivo, 'Segoe UI', system-ui, sans-serif"

CSS = f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800&display=swap"
      rel="stylesheet">
<style>
:root {{ --ink:{INK}; --panel:{PANEL}; --line:{LINE}; --text:{TEXT}; --muted:{MUTED};
        --sodium:{SODIUM}; }}
html, body, .stApp, [class*="st-"], button, input, textarea {{ font-family: {FONT}; }}
.stApp {{ background: var(--ink); color: var(--text); }}
.block-container {{ padding-top: 2.4rem; max-width: 1240px; }}
h1, h2, h3 {{ font-family: {FONT}; font-stretch: 112%; letter-spacing: -0.015em; }}
h1 {{ font-weight: 800; font-size: 2.6rem; line-height: 1.05; }}
[data-testid="stSidebar"] {{ background: {PANEL}; border-right: 1px solid var(--line); }}
.muted {{ color: var(--muted); font-size: 0.9rem; }}
:focus-visible {{ outline: 2px solid var(--sodium) !important; outline-offset: 2px; }}

/* Model readouts (Try it): a bar per model with the 0.5 decision tick. */
.readout {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 0.15rem 1rem;
           padding: 0.8rem 0; border-bottom: 1px solid var(--line); }}
.readout .name {{ font-weight: 650; font-stretch: 106%; }}
.readout .meta {{ color: var(--muted); font-size: 0.82rem; }}
.readout .p {{ font-variant-numeric: tabular-nums; font-size: 1.7rem; font-weight: 750;
              font-stretch: 112%; text-align: right; grid-row: span 2; align-self: center; }}
.readout .verdict {{ font-size: 0.8rem; color: var(--muted); display: block; font-weight: 500;
                    font-stretch: 100%; }}
.track {{ grid-column: 1 / -1; position: relative; height: 10px; background: #0a1220;
         border-radius: 5px; overflow: hidden; margin-top: 0.35rem; }}
.fill {{ height: 100%; border-radius: 5px; transform-origin: left center;
        animation: grow 900ms cubic-bezier(.2,.7,.2,1) both; }}
.tick {{ position: absolute; left: 50%; top: -2px; bottom: -2px; width: 2px;
        background: var(--text); opacity: .55; }}
@keyframes grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}

/* Overview hero: the viewfinder. */
.hero {{ display: grid; grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); gap: 3rem;
        align-items: center; margin: 1rem 0 3.2rem; }}
.hero h1 {{ font-size: clamp(2.2rem, 4.2vw, 3.6rem); margin: 0 0 1.1rem; }}
.step .big.word {{ font-size: 1.45rem; padding-top: .45rem; }}
.hero p {{ font-size: 1.15rem; line-height: 1.55; color: var(--muted); max-width: 34em; }}
.finder {{ position: relative; padding: 14px; }}
.finder img {{ width: 100% !important; max-width: none !important; display: block;
               border-radius: 2px; }}
.finder::before, .finder::after, .finder .c3, .finder .c4 {{ content: ""; position: absolute;
        width: 34px; height: 34px; border: 3px solid var(--sodium); }}
.finder::before {{ top: 0; left: 0; border-right: 0; border-bottom: 0; }}
.finder::after {{ top: 0; right: 0; border-left: 0; border-bottom: 0; }}
.finder .c3 {{ bottom: 0; left: 0; border-right: 0; border-top: 0; }}
.finder .c4 {{ bottom: 0; right: 0; border-left: 0; border-top: 0; }}
.finder .rec {{ position: absolute; top: 24px; left: 26px; font-size: .78rem; color: var(--text);
               background: rgba(13,23,38,.72); padding: .15rem .5rem; border-radius: 3px; }}

/* Pipeline: a real sequence, so it is numbered. */
.steps {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0;
         border-top: 1px solid var(--line); margin: 0.5rem 0 1rem; }}
.step {{ padding: 1.2rem 1.4rem 1.2rem 0; }}
.step + .step {{ padding-left: 1.4rem; border-left: 1px solid var(--line); }}
.step .n {{ color: var(--sodium); font-weight: 800; font-stretch: 125%; font-size: 1rem; }}
.step h3 {{ margin: .3rem 0 .4rem; font-size: 1.3rem; }}
.step .big {{ font-size: 2.1rem; font-weight: 800; font-stretch: 118%;
             font-variant-numeric: tabular-nums; line-height: 1.1; }}
.step p {{ color: var(--muted); font-size: .92rem; line-height: 1.5; margin: .4rem 0 0; }}
.shrink {{ font-size: 1.25rem; margin: 1.2rem 0 2.8rem; color: var(--text); }}
.shrink b {{ color: var(--sodium); font-stretch: 118%; }}
.measure {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 2.2rem;
           margin-bottom: 2rem; }}
.measure h3 {{ font-size: 1.15rem; margin: 0 0 .4rem; }}
.measure p {{ color: var(--muted); line-height: 1.55; margin: 0; }}

/* Dataset chips. */
.chip {{ display: inline-block; padding: .08rem .5rem; border-radius: 999px; font-size: .8rem;
        margin: .15rem .2rem 0 0; border: 1px solid var(--line); font-variant-numeric: tabular-nums; }}
.ok {{ background: rgba(25,158,112,.18); }} .bad {{ background: rgba(230,103,103,.22); }}
.legend .chip {{ background: var(--panel); }}

@media (max-width: 860px) {{
  .hero, .measure {{ grid-template-columns: 1fr; gap: 1.6rem; }}
  .steps {{ grid-template-columns: 1fr 1fr; }}
  .step:nth-child(3) {{ padding-left: 0; border-left: 0; }}
}}
@media (prefers-reduced-motion: reduce) {{ .fill {{ animation: none; }} }}
</style>
"""


def css_block() -> str:
    """CSS without blank lines or comments: a blank line ends Markdown's raw-HTML block."""
    lines = (line for line in CSS.splitlines() if line.strip())
    return "\n".join(line for line in lines if not line.lstrip().startswith("/*"))


def altair_theme() -> dict[str, Any]:
    """Altair config for the dark stage: transparent ground, recessive grid, text tokens."""
    axis = {"labelColor": MUTED, "titleColor": MUTED, "gridColor": LINE, "domainColor": LINE,
            "tickColor": LINE, "labelFont": "Archivo", "titleFont": "Archivo",
            "labelFontSize": 12, "titleFontSize": 12, "titleFontWeight": 500}  # fmt: skip
    return {
        "config": {
            "background": "transparent",
            "view": {"stroke": None},
            "axis": axis,
            "legend": {
                "labelColor": TEXT,
                "titleColor": MUTED,
                "labelFont": "Archivo",
                "titleFont": "Archivo",
                "labelFontSize": 12,
            },
        }
    }
