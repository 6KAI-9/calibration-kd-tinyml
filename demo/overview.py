"""Overview: the question, one image seen by teacher and deployed student, and the pipeline.

Every number on this page is read from ``artifacts/demo`` (model table, per-image predictions).
"""

from __future__ import annotations

import base64
import html
import json
from typing import Any

import streamlit as st

from demo import core
from demo.theme import COLORS

REFERENCE, STUDENT, DEPLOYED = "teacher_a", "c1_fp32", "c1_int8"


def hero_item(
    items: list[dict[str, Any]], reference: str, deployed: str
) -> dict[str, Any] | None:
    """The VWW-test person both models find, with the widest gap in p(person); lowest index on ties."""
    candidates = [
        i for i in items
        if i["split"] == "vww_test" and i["label"] == 1 and reference in i["p"]
        and deployed in i["p"] and core.is_person(i["p"][reference])
        and core.is_person(i["p"][deployed])
    ]  # fmt: skip
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda i: (-abs(i["p"][reference] - i["p"][deployed]), i["index"]),
    )


def footprint(
    rows: list[dict[str, Any]], teacher: str, student: str, deployed: str
) -> list[dict[str, Any]]:
    """Size and parameters of teacher, FP32 student and INT8 student; empty if any is missing."""
    by_key = {r["key"]: r for r in rows}
    if not all(k in by_key for k in (teacher, student, deployed)):
        return []
    return [
        {"key": k, "size_kb": by_key[k]["size_kb"], "params": by_key[k]["params"]}
        for k in (teacher, student, deployed)
    ]


def shrink(steps: list[dict[str, Any]]) -> float:
    """How many times smaller the deployed file is than the teacher's."""
    return float(steps[0]["size_kb"] / steps[-1]["size_kb"])


def _size(kb: float) -> str:
    return f"{kb / 1024:,.1f} MB" if kb >= 1024 else f"{kb:,.0f} KB"


def _params(n: int) -> str:
    return (
        f"{n / 1e6:,.1f} M parameters" if n >= 1e6 else f"{n / 1e3:,.0f} K parameters"
    )


def _bar(p: float, key: str) -> str:
    return (
        f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%;'
        f'background:{COLORS[key]}"></div><div class="tick"></div></div>'
    )


def readout(name: str, meta: str, p: float, key: str) -> str:
    """One model's p(person) as text plus a bar with the 0.5 decision tick."""
    verdict = "person" if core.is_person(p) else "no person"
    return (
        f'<div class="readout"><div class="name">{html.escape(name)}</div>'
        f'<div class="p">{p:.2f}<span class="verdict">{verdict}</span></div>'
        f'<div class="meta">{html.escape(meta)}</div>{_bar(p, key)}</div>'
    )


def page() -> None:
    """The landing page."""
    root = core.assets_dir()
    rows = json.loads((root / "model_table.json").read_text("utf-8"))["models"]
    items = json.loads((root / "items.json").read_text("utf-8"))
    labels = {r["key"]: r for r in rows}
    item = hero_item(items, REFERENCE, DEPLOYED)
    figure = ""
    if item is not None:
        jpeg = base64.b64encode((root / item["file"]).read_bytes()).decode()
        int8_kb = labels[DEPLOYED]["size_kb"] if DEPLOYED in labels else None
        status = f"INT8 model, {_size(int8_kb)}" if int8_kb else "INT8 model"
        figure = (
            f'<div class="device"><div class="screen"><div class="bar"><span class="lens"></span>'
            f"<span>{status}</span></div>"
            f'<div class="finder"><img alt="A VWW test image that contains a person" '
            f'style="width:100%" src="data:image/jpeg;base64,{jpeg}"><span class="c3"></span><span class="c4"></span>'
            f'<span class="rec">VWW test image {item["index"]}, contains a person</span></div>'
            + readout("ResNet-50 teacher", "the accurate reference, 224×224",
                      item["p"][REFERENCE], REFERENCE)
            + readout("MobileNet student, INT8", "the file that ships, 96×96",
                      item["p"][DEPLOYED], DEPLOYED)
            + "</div></div>"
        )  # fmt: skip
    st.markdown(
        '<div class="hero"><div><span class="pill">Knowledge distillation meets 8-bit '
        "microcontrollers</span><h1>Is someone there, and how sure is the model?</h1>"
        "<p>A camera with a microcontroller has to decide on its own. A confident wrong answer "
        "costs more than an unsure one, so the model's confidence has to mean something.</p>"
        "<p>We distil a large network into one small enough for that chip, squeeze it to 8-bit "
        "integers, and measure whether its confidence stays honest at each step.</p></div>"
        f"<div>{figure}</div></div>",
        unsafe_allow_html=True,
    )
    steps = footprint(rows, REFERENCE, STUDENT, DEPLOYED)
    if steps:
        t, s, d = steps
        st.markdown(
            '<div class="steps">'
            f'<div class="step"><span class="n">1</span><h3>Teacher</h3>'
            f'<div class="big">{_size(t["size_kb"])}</div>'
            f"<p>ResNet-50 at 224×224, {_params(t['params'])}. Accurate, far too big for a chip.</p></div>"
            '<div class="step"><span class="n">2</span><h3>Distil</h3>'
            '<div class="big word">soft labels</div>'
            "<p>The student learns from the teacher's softened probabilities as well as the "
            "true label. Temperature and weight are provisional until the sweep.</p></div>"
            f'<div class="step"><span class="n">3</span><h3>Student</h3>'
            f'<div class="big">{_size(s["size_kb"])}</div>'
            f"<p>MobileNetV1 ×0.25 at 96×96, {_params(s['params'])}, 32-bit floats.</p></div>"
            f'<div class="step"><span class="n">4</span><h3>INT8 on device</h3>'
            f'<div class="big">{_size(d["size_kb"])}</div>'
            "<p>The same network in 8-bit integers. This file is what we evaluate.</p></div>"
            "</div>"
            f'<p class="shrink">The deployed file is <b>{shrink(steps):,.0f}× smaller</b> '
            f"than its teacher.</p>",
            unsafe_allow_html=True,
        )  # fmt: skip
    st.markdown(
        '<div class="measure">'
        "<div><h3>Accuracy</h3><p>How often the yes/no answer is right, on VWW test and Wake "
        "Vision validation.</p></div>"
        "<div><h3>Calibration</h3><p>Whether a 0.8 means right about 80% of the time. "
        "Measured as expected calibration error: lower is more honest.</p></div>"
        "<div><h3>Survival</h3><p>Whether distillation and 8-bit quantization keep or break "
        "that honesty, on the file that actually ships.</p></div></div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"One training seed per model, so differences are descriptive, not significant. "
        f"{labels[REFERENCE]['label'] if REFERENCE in labels else 'The teacher'} is the "
        "accurate reference, not the on-device model."
    )
