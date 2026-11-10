"""Person detection on a microcontroller budget: demo.

Launch (native Windows, CPU only): ``powershell -ExecutionPolicy Bypass -File demo\\run.ps1``.
Everything shown comes from ``artifacts/demo`` (built by ``scripts/build_demo_assets.py`` from the
project's results files and per-image predictions). Single seed per model, no seed spread.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo import core, nav, overview, theme, views

st.set_page_config(page_title="Person detection demo", layout="wide")
st.markdown(theme.css_block(), unsafe_allow_html=True)

if not (core.assets_dir() / "models.json").is_file():
    st.error(
        "Demo assets are missing. Build them in WSL with "
        "`python scripts/build_demo_assets.py` (see the script's docstring)."
    )
    st.stop()

PAGES = {
    "overview": overview.page,
    "dataset": views.dataset,
    "models": views.models,
    "try": views.try_it,
}
pages = [
    st.Page(PAGES[key], title=nav.TITLES[key], url_path=key, default=key == "overview")
    for key in nav.ORDER
]
current = st.navigation(pages, position="hidden")
# The nav lives in the page flow, so it scrolls away instead of covering the content.
with st.container(horizontal=True, horizontal_alignment="center", key="topnav"):
    for page in pages:
        st.page_link(page, label=page.title)
current.run()
_note = json.loads((core.assets_dir() / "model_table.json").read_text("utf-8"))["note"]
st.caption(
    f"Honest reporting: {_note}. With this few seeds, differences between models are "
    "descriptive, not significant. The ResNet50 teacher is the accurate reference, not the "
    "on-device model. The Wake Vision test split stays sealed."
)
