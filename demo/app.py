"""Person detection on a microcontroller budget — demo.

Launch (native Windows, CPU only): ``powershell -ExecutionPolicy Bypass -File demo\\run.ps1``.
Everything shown comes from ``artifacts/demo`` (built by ``scripts/build_demo_assets.py`` from the
project's results files and per-image predictions). Single seed per model, no seed spread.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo import core, views

st.set_page_config(page_title="Person detection demo", page_icon="🧍", layout="wide")
st.markdown(
    """<style>
    .block-container {padding-top: 2.2rem; max-width: 1280px;}
    .card {background: #ffffff; border: 1px solid #e3e6ec; border-radius: 10px;
           padding: 0.9rem 1rem; margin-bottom: 0.7rem;}
    .card h4 {margin: 0 0 0.2rem 0; font-size: 1.0rem;}
    .muted {color: #5b6070; font-size: 0.85rem;}
    .verdict-yes {color: #0b7a3e; font-weight: 600;}
    .verdict-no {color: #444a59; font-weight: 600;}
    .chip {display: inline-block; padding: 0.05rem 0.45rem; border-radius: 999px;
           font-size: 0.78rem; margin: 0.1rem 0.15rem 0 0; border: 1px solid #d5d9e2;}
    .ok {background: #e8f5ee;} .bad {background: #fdecec;}
    </style>""",
    unsafe_allow_html=True,
)

if not (core.assets_dir() / "models.json").is_file():
    st.error(
        "Demo assets are missing. Build them in WSL with "
        "`python scripts/build_demo_assets.py` (see the script's docstring)."
    )
    st.stop()

pages = [
    st.Page(views.try_it, title="Try it", icon="📷", default=True, url_path="try"),
    st.Page(views.dataset, title="Dataset", icon="🖼️", url_path="dataset"),
    st.Page(views.models, title="Models", icon="📊", url_path="models"),
]
with st.sidebar:
    st.markdown("### Person detection")
    st.caption(
        "A 0.25-width MobileNetV1 at 96×96, small enough for a microcontroller, "
        "taught by a ResNet-50 through knowledge distillation."
    )
st.navigation(pages).run()
with st.sidebar:
    st.divider()
    st.caption(
        "**Honest reporting.** One training seed per model, so no seed spread: differences "
        "between models are descriptive, not significant. ResNet-50 is the accurate "
        "reference, not the on-device model. Wake Vision test stays sealed."
    )
