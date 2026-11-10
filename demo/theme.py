"""Option B (Figma "Person detection demo, style options"): midnight black, electric cobalt,
acid lime for highlights, one typeface (Geist), cobalt glow behind the hero only.

Model colours are the dataviz reference palette's dark column, validated against PANEL and INK
(``validate_palette.js --mode dark --surface #181818`` and ``#000000``: all checks pass). Cobalt
is the action colour; lime only highlights (deployed model, INT8 step, focus ring) and never
encodes a model in charts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

STATIC = Path(__file__).resolve().parent / "static"

INK = "#000000"  # Surface/Base
PANEL = "#181818"  # Surface/Primary
PANEL_2 = "#1f1f1f"  # Surface/Primary-subtle
RAISED = "#272727"  # Surface/Secondary
LINE = "#313131"  # Border/Primary
TEXT = "#f5f5f5"  # Text/Primary
MUTED = "#c2c2c2"  # Text/Secondary
FAINT = "#808080"  # Text/Tertiary
COBALT = "#2e5bff"  # Action/Primary
COBALT_HOVER = "#2040b3"  # Action/Primary-Hover
COBALT_TEXT = "#7d97ff"  # Text/Info
LIME = "#c6ff3d"  # Surface/Accent, Text/Highlight
REVEAL_MUTED = "#4a4a4a"  # Text/Reveal-muted

# Fixed slot per model, never cycled (dark steps of the validated reference palette).
COLORS = {
    "teacher_a": "#3987e5", "baseline_fp32": "#d95926", "baseline_int8": "#199e70",
    "c1_fp32": "#c98500", "c1_int8": "#d55181", "teacher_b": "#008300",
    "c3_fp32": "#9085e9", "c3_int8": "#e66767",
}  # fmt: skip

FONT = "Geist, 'Segoe UI', system-ui, sans-serif"
EASE = "cubic-bezier(.22,1,.36,1)"

# Geist (SIL OFL 1.1, demo/static/fonts/OFL-Geist.txt) is served by Streamlit's static route, so
# the demo renders the same offline. The CSS never sets font-family broadly: that would turn
# Material icon ligatures into their names ("keyboard_double_arrow_left").
_RANGES = {
    "geist-latin.woff2": (
        "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, "
        "U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, "
        "U+FEFF, U+FFFD"
    ),
    "geist-latin-ext.woff2": (
        "U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+1D00-1DBF, "
        "U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C4, U+2113, U+2C60-2C7F, "
        "U+A720-A7FF"
    ),
}
_FACES = "".join(
    f"@font-face {{ font-family: 'Geist'; src: url('app/static/fonts/{name}') format('woff2');"
    f" font-weight: 100 900; font-display: swap; unicode-range: {rng}; }}\n"
    for name, rng in _RANGES.items()
)

CSS = f"""
<style>
{_FACES}
:root {{ --ink:{INK}; --panel:{PANEL}; --panel2:{PANEL_2}; --raised:{RAISED}; --line:{LINE};
        --text:{TEXT}; --muted:{MUTED}; --faint:{FAINT}; --cobalt:{COBALT};
        --cobalt-hover:{COBALT_HOVER}; --lime:{LIME}; --ease:{EASE}; }}
.stApp {{ background: var(--ink); color: var(--text); }}
.block-container {{ padding-top: 24px; max-width: 1280px; }}
h1, h2, h3 {{ font-family: {FONT}; letter-spacing: -0.02em; font-weight: 600; }}
h1 {{ font-size: 48px; line-height: 48px; }}
[data-testid="stHeader"] {{ display: none; }}
.st-key-topnav {{ width: fit-content !important; margin: 0 auto 32px; padding: 4px 8px;
                 gap: 4px; border-radius: 9999px; border: 1px solid var(--line);
                 background: var(--panel); position: relative; z-index: 2; }}
.st-key-topnav [data-testid="stPageLink"] a {{ border-radius: 9999px; padding: 4px 12px; }}
.st-key-topnav [data-testid="stPageLink"] a[aria-current="page"] {{ background: var(--raised); }}
.muted {{ color: var(--muted); font-size: 14px; line-height: 20px; }}
:focus-visible {{ outline: 2px solid var(--lime) !important; outline-offset: 2px; }}
.readout {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2px 16px;
           padding: 12px 0; border-bottom: 1px solid var(--line); }}
.readout .name {{ font-weight: 500; font-size: 16px; line-height: 24px; }}
.readout .meta {{ color: var(--faint); font-size: 14px; line-height: 20px; }}
.readout .p {{ font-variant-numeric: tabular-nums; font-size: 30px; line-height: 36px;
              font-weight: 600; text-align: right; grid-row: span 2; align-self: center; }}
.readout .verdict {{ font-size: 12px; line-height: 16px; color: var(--faint); display: block;
                    font-weight: 500; }}
.track {{ grid-column: 1 / -1; position: relative; height: 8px; background: var(--raised);
         border-radius: 9999px; overflow: hidden; margin-top: 8px; }}
.fill {{ height: 100%; border-radius: 9999px; transform-origin: left center;
        animation: grow 800ms var(--ease) both; }}
.tick {{ position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: var(--text); }}
@keyframes grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
.w {{ display: inline-block; white-space: pre; animation: pop 600ms var(--ease) both;
     animation-delay: var(--d); }}
@keyframes pop {{ from {{ opacity: 0; transform: translateY(24px) scale(.96); }}
                 to {{ opacity: 1; transform: none; }} }}
.hero {{ position: relative; isolation: isolate; text-align: center; padding: 64px 24px 80px;
        margin: -32px -48px 32px; }}
.glow {{ position: absolute; z-index: -1; border-radius: 50%; filter: blur(120px);
        pointer-events: none; }}
.glow.a {{ width: 820px; height: 620px; left: 18%; top: 40px; background: {COBALT}; opacity: .55; }}
.glow.b {{ width: 900px; height: 520px; left: -12%; top: 420px; background: #18318a; opacity: .8; }}
.glow.c {{ width: 520px; height: 520px; right: -8%; top: -80px; background: {COBALT}; opacity: .35; }}
.glow.d {{ width: 320px; height: 260px; right: 14%; top: 440px; background: {LIME}; opacity: .16; }}
.hero h1 {{ font-size: 60px; line-height: 60px; font-weight: 600; max-width: 680px;
           margin: 0 auto 24px; color: var(--text); text-wrap: balance; }}
[data-testid="stHeaderActionElements"] {{ display: none; }}
.hero .sub {{ font-size: 18px; line-height: 28px; color: var(--muted); max-width: 680px;
             margin: 0 auto 32px; text-wrap: pretty; }}
.actions {{ display: flex; gap: 16px; justify-content: center; margin-bottom: 16px; }}
.btn {{ display: inline-block; padding: 8px 16px; border-radius: 9999px; font-size: 16px;
       line-height: 24px; font-weight: 600; text-decoration: none !important;
       transition: background-color 300ms var(--ease), transform 300ms var(--ease); }}
.btn:active {{ transform: scale(.98); }}
.btn.primary {{ background: var(--cobalt); color: #ffffff !important; }}
.btn.primary:hover {{ background: var(--cobalt-hover); }}
.btn.secondary {{ border: 1px solid var(--line); color: var(--text) !important; }}
.btn.secondary:hover {{ background: var(--panel2); }}
.proof {{ font-size: 12px; line-height: 16px; color: var(--faint); }}
.browser {{ max-width: 1040px; margin: 64px auto 0; border-radius: 24px; overflow: hidden;
           background: var(--panel); border: 1px solid var(--line); text-align: left;
           box-shadow: 0 40px 80px -20px rgba(0,0,0,.6); }}
.browser .bar {{ display: flex; align-items: center; gap: 8px; padding: 12px 16px;
                background: var(--panel2); color: var(--faint); font-size: 14px; }}
.browser .dot {{ width: 10px; height: 10px; border-radius: 50%; background: var(--raised); }}
.browser .body {{ display: grid; grid-template-columns: minmax(0, 440px) minmax(0, 1fr);
                 gap: 32px; padding: 32px; align-items: start; }}
.shot {{ position: relative; border-radius: 8px; overflow: hidden; background: var(--raised); }}
.shot img {{ display: block; width: 100% !important; max-width: none !important;
            aspect-ratio: 4 / 3; object-fit: cover; }}
.shot .cap {{ position: absolute; left: 16px; bottom: 16px; padding: 4px 8px; border-radius: 6px;
             font-size: 14px; line-height: 20px; background: rgba(0,0,0,.72); color: var(--text); }}
.note {{ font-size: 14px; line-height: 20px; color: var(--faint); margin-top: 16px; }}
.section-title {{ font-size: 24px; line-height: 32px; font-weight: 600; margin: 0 0 32px; }}
.steps {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px;
         margin-bottom: 96px; }}
.step {{ padding: 24px; border-radius: 16px; border: 1px solid var(--line); background: var(--panel); }}
.step.hl {{ border-color: var(--lime); }}
.step .n {{ color: var(--lime); font-size: 14px; line-height: 20px; font-weight: 500; }}
.step h3 {{ margin: 8px 0; font-size: 20px; line-height: 28px; }}
.step .big {{ font-size: 30px; line-height: 36px; font-weight: 600;
             font-variant-numeric: tabular-nums; }}
.step.hl .big {{ color: var(--lime); }}
.step p {{ color: var(--muted); font-size: 14px; line-height: 20px; margin: 8px 0 0; }}
.tagline {{ background: var(--panel); text-align: center; padding: 96px 24px;
           margin: 0 -48px 48px; }}
.tagline h2 {{ font-size: 48px; line-height: 48px; max-width: 900px; margin: 0 auto; }}
.tagline .rw {{ color: var(--text); }}
@supports (animation-timeline: view()) {{
  .tagline .rw {{ color: {REVEAL_MUTED}; animation: reveal linear both;
                 animation-timeline: view(); animation-range: var(--r0) var(--r1); }}
  @keyframes reveal {{ to {{ color: var(--text); }} }}
}}
.chip {{ display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 12px;
        line-height: 16px; margin: 4px 4px 0 0; border: 1px solid var(--line);
        font-variant-numeric: tabular-nums; }}
.ok {{ background: rgba(25,158,112,.2); }} .bad {{ background: rgba(230,103,103,.24); }}
.legend .chip {{ background: var(--panel); }}
@media (max-width: 860px) {{
  .browser .body {{ grid-template-columns: 1fr; }}
  .steps {{ grid-template-columns: 1fr 1fr; }}
  .hero h1 {{ font-size: 36px; line-height: 40px; }}
  .tagline h2 {{ font-size: 30px; line-height: 36px; }}
}}
@media (max-width: 520px) {{ .steps {{ grid-template-columns: 1fr; }} }}
@media (prefers-reduced-motion: reduce) {{
  .fill, .w {{ animation: none; }}
  .tagline .rw {{ animation: none; color: var(--text); }}
}}
</style>
"""


def css_block() -> str:
    """CSS without blank lines or comments: a blank line ends Markdown's raw-HTML block."""
    lines = (line for line in CSS.splitlines() if line.strip())
    return "\n".join(line for line in lines if not line.lstrip().startswith("/*"))


def altair_theme() -> dict[str, Any]:
    """Altair config for the dark theme: transparent ground, recessive grid, text tokens."""
    axis = {"labelColor": MUTED, "titleColor": MUTED, "gridColor": LINE, "domainColor": LINE,
            "tickColor": LINE, "labelFont": "Geist", "titleFont": "Geist",
            "labelFontSize": 12, "titleFontSize": 12, "titleFontWeight": 500}  # fmt: skip
    legend = {"labelColor": TEXT, "titleColor": MUTED, "labelFont": "Geist",
              "titleFont": "Geist", "labelFontSize": 12}  # fmt: skip
    return {
        "config": {
            "background": "transparent",
            "view": {"stroke": None},
            "axis": axis,
            "legend": legend,
        }
    }
