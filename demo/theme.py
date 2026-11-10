"""Stage theme for a projector: night-lens ink, sodium-lamp accent, one type family (Archivo).

The model colours are the dataviz reference palette's *dark* column, validated against PANEL
(``validate_palette.js --mode dark --surface #16263D``: all checks pass). The accent is for chrome
only (viewfinder brackets, step numerals) and never encodes a model.
"""

from __future__ import annotations

from pathlib import Path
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

STATIC = Path(__file__).resolve().parent / "static"
FONT = "Archivo, 'Segoe UI', system-ui, sans-serif"
GLOW_BLUE, GLOW_VIOLET = "rgba(57,135,229,.48)", "rgba(144,133,233,.40)"

# Archivo (SIL OFL, demo/static/fonts/OFL.txt) is served by Streamlit's static route, so the
# demo renders the same with no internet. The theme's font (config.toml) carries the family to
# Streamlit's own widgets; the CSS never sets font-family broadly, because that would turn
# Material icon ligatures into their names ("keyboard_double_arrow_left").
_FACES = "".join(
    f"@font-face {{ font-family: 'Archivo'; src: url('app/static/fonts/{name}') format('woff2');"
    f" font-weight: 100 900; font-stretch: 62% 125%; font-display: swap; unicode-range: {rng}; }}\n"
    for name, rng in (
        ("archivo-latin.woff2", ("U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, "
         "U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, "
         "U+2193, U+2212, U+2215, U+FEFF, U+FFFD")),
        ("archivo-latin-ext.woff2", ("U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, "
         "U+02DD-02FF, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, "
         "U+20AD-20C4, U+2113, U+2C60-2C7F, U+A720-A7FF")),
    )
)  # fmt: skip

CSS = f"""
<style>
{_FACES}
:root {{ --ink:{INK}; --panel:{PANEL}; --line:{LINE}; --text:{TEXT}; --muted:{MUTED};
        --sodium:{SODIUM}; }}
.stApp {{ background: var(--ink); color: var(--text); }}
.block-container {{ padding-top: 2.4rem; max-width: 1240px; }}
h1, h2, h3 {{ font-family: {FONT}; font-stretch: 112%; letter-spacing: -0.015em; }}
h1 {{ font-weight: 800; font-size: 2.6rem; line-height: 1.05; }}
[data-testid="stSidebar"] {{ background: {PANEL}; border-right: 1px solid var(--line); }}
[data-testid="stSidebarNavLink"] {{ border-radius: 8px; }}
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
.hero {{ position: relative; display: grid; isolation: isolate;
        grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); gap: 3.2rem; align-items: center;
        margin: 0 0 3.4rem; padding: 3.2rem 2.6rem; border-radius: 28px; overflow: hidden;
        border: 1px solid rgba(154,170,192,.16);
        background: radial-gradient(60% 80% at 8% 0%, {GLOW_BLUE}, transparent 70%),
                    radial-gradient(50% 70% at 100% 100%, {GLOW_VIOLET}, transparent 70%),
                    radial-gradient(30% 40% at 78% 45%, rgba(242,179,61,.14), transparent 70%),
                    linear-gradient(180deg, #111e33, #0d1726); }}
.hero::after {{ content: ""; position: absolute; inset: 0; z-index: -1; opacity: .35;
               background-image: linear-gradient(rgba(154,170,192,.07) 1px, transparent 1px),
               linear-gradient(90deg, rgba(154,170,192,.07) 1px, transparent 1px);
               background-size: 44px 44px;
               mask-image: radial-gradient(70% 70% at 50% 40%, #000, transparent); }}
.pill {{ display: inline-block; padding: .3rem .85rem; border-radius: 999px; font-size: .85rem;
        color: var(--text); background: rgba(22,38,61,.7); border: 1px solid rgba(154,170,192,.28);
        margin-bottom: 1.3rem; }}
.hero h1 {{ font-size: clamp(2.2rem, 4.2vw, 3.6rem); margin: 0 0 1.1rem; color: transparent;
           background: linear-gradient(180deg, #ffffff 30%, #b9c8de); -webkit-background-clip: text;
           background-clip: text; }}
.step .big.word {{ font-size: 1.45rem; padding-top: .45rem; }}
.hero p {{ font-size: 1.12rem; line-height: 1.6; color: var(--muted); max-width: 34em; }}
.device {{ border-radius: 26px; padding: 12px; transform: perspective(1400px) rotateY(-9deg)
          rotateX(4deg); transform-origin: 60% 50%; background: linear-gradient(160deg, #23385a, #0a1220);
          box-shadow: 0 30px 80px -20px rgba(0,0,0,.65), 0 0 0 1px rgba(154,170,192,.22),
                      0 0 60px -10px {GLOW_BLUE}; }}
.device .screen {{ border-radius: 16px; background: #0a1220; padding: 12px 14px 6px; }}
.device .bar {{ display: flex; justify-content: space-between; align-items: center;
               font-size: .78rem; color: var(--muted); padding: 0 2px 10px; }}
.device .lens {{ width: 10px; height: 10px; border-radius: 50%; background: #070d18;
                box-shadow: 0 0 0 2px #2a3f5e, inset 0 0 3px #3987e5; }}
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
.steps {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1rem;
         margin: 0.5rem 0 1rem; }}
.step {{ padding: 1.3rem 1.4rem; border-radius: 18px; border: 1px solid rgba(154,170,192,.16);
        background: linear-gradient(180deg, rgba(22,38,61,.85), rgba(13,23,38,.6)); }}
.step:last-child {{ border-color: rgba(242,179,61,.45);
                   background: radial-gradient(90% 70% at 50% 0%, rgba(242,179,61,.12), transparent),
                               linear-gradient(180deg, rgba(22,38,61,.85), rgba(13,23,38,.6)); }}
.step .n {{ color: var(--sodium); font-weight: 800; font-stretch: 125%; font-size: 1rem; }}
.step h3 {{ margin: .3rem 0 .4rem; font-size: 1.2rem; white-space: nowrap; }}
.step .big {{ font-size: 2.1rem; font-weight: 800; font-stretch: 118%;
             font-variant-numeric: tabular-nums; line-height: 1.1; }}
.step p {{ color: var(--muted); font-size: .92rem; line-height: 1.5; margin: .4rem 0 0; }}
.shrink {{ font-size: 1.25rem; margin: 1.8rem 0 2.8rem; color: var(--text); }}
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
  .hero {{ padding: 1.8rem 1.2rem; }}
  .device {{ transform: none; }}
}}
@media (max-width: 520px) {{
  .steps {{ grid-template-columns: 1fr; }}
  .steps {{ grid-template-columns: 1fr 1fr; }}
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
