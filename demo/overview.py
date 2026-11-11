"""Overview (Option B): the question, a random test image read by teacher and deployed student,
the pipeline, and the tagline.

Every number on this page is read from ``artifacts/demo`` (model table, per-image predictions).
"""

from __future__ import annotations

import base64
import html
import json
import random
from typing import Any

import streamlit as st

from demo import core
from demo.theme import COBALT, COLORS, LIME

REFERENCE, STUDENT, DEPLOYED = "teacher_a", "c1_fp32", "c1_int8"
TEACHER_BAR, DEPLOYED_BAR = "#5679ff", LIME  # Data/Teacher, Data/Deployed
HEADLINE = "Is someone there\nHow sure is the model"


def hero_item(
    items: list[dict[str, Any]], reference: str, deployed: str, rng: random.Random
) -> dict[str, Any] | None:
    """A random image that contains a person both models find, so each page load differs."""
    candidates = [
        i for i in items
        if i["label"] == 1 and reference in i["p"] and deployed in i["p"]
        and core.is_person(i["p"][reference]) and core.is_person(i["p"][deployed])
    ]  # fmt: skip
    return rng.choice(candidates) if candidates else None


def _lerp(a: str, b: str, t: float) -> str:
    ca = [int(a[i : i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(
        f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb, strict=True)
    )


def words(
    text: str,
    start_ms: int = 0,
    step_ms: int = 60,
    colors: tuple[str, str] | None = None,
) -> str:
    """Each word in its own span with a growing delay, so the words pop up in reading order.

    ``colors`` steps each line's words from the first colour to the second: a text gradient
    on the parent cannot paint through words that animate on their own.
    """
    out, k = [], 0
    for li, line in enumerate(text.split("\n")):
        if li:
            out.append("<br>")
        parts = line.split(" ")
        for j, word in enumerate(parts):
            tint = ""
            if colors:
                tint = f";color:{_lerp(*colors, j / max(len(parts) - 1, 1))}"
            out.append(
                f'<span class="w" style="--d:{start_ms + k * step_ms}ms{tint}">'
                f"{html.escape(word)} </span>"
            )
            k += 1
    return "".join(out)


def seed_line(rows: list[dict[str, Any]]) -> str:
    """The hero's honesty line, from how many seeds the model table covers."""
    most = max(int(r.get("seeds", 1)) for r in rows)
    if most <= 1:
        return "Single training seed per model"
    return f"Up to {most} training seeds per model, ranges on the Models page"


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


def readout(name: str, meta: str, p: float, key: str, color: str | None = None) -> str:
    """One model's p(person) as text plus a bar with the 0.5 decision tick."""
    verdict = "person" if core.is_person(p) else "no person"
    bar = (
        f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%;'
        f'background:{color or COLORS.get(key, COBALT)}"></div><div class="tick"></div></div>'
    )
    return (
        f'<div class="readout"><div class="name">{html.escape(name)}</div>'
        f'<div class="p">{p:.2f}<span class="verdict">{verdict}</span></div>'
        f'<div class="meta">{html.escape(meta)}</div>{bar}</div>'
    )


def _browser(root: Any, item: dict[str, Any], sizes: dict[str, str]) -> str:
    jpeg = base64.b64encode((root / item["file"]).read_bytes()).decode()
    split = core.SPLITS.get(item["split"], item["split"])
    return (
        '<div class="browser"><div class="bar"><span class="dot"></span><span class="dot"></span>'
        '<span class="dot"></span><span>localhost:8501/try</span></div><div class="body">'
        f'<div class="shot"><img alt="A test image that contains a person" '
        f'src="data:image/jpeg;base64,{jpeg}"><span class="cap">{html.escape(split)}, '
        f"image {item['index']}, contains a person</span></div><div>"
        + readout("ResNet50 teacher", f"Accurate reference, 224 px, {sizes[REFERENCE]}",
                  item["p"][REFERENCE], REFERENCE, TEACHER_BAR)
        + readout("MobileNet student, INT8", f"The file that ships, 96 px, {sizes[DEPLOYED]}",
                  item["p"][DEPLOYED], DEPLOYED, DEPLOYED_BAR)
        + '<p class="note">The white marker is the 0.5 decision line. Right of it, the model '
        "says person. Reload the page for another image.</p></div></div></div>"
    )  # fmt: skip


def page() -> None:
    """The landing page."""
    root = core.assets_dir()
    rows = json.loads((root / "model_table.json").read_text("utf-8"))["models"]
    items = json.loads((root / "items.json").read_text("utf-8"))
    sizes = {r["key"]: _size(r["size_kb"]) for r in rows}
    item = hero_item(items, REFERENCE, DEPLOYED, random.Random())
    deployed = sizes.get(DEPLOYED, "a few hundred KB")
    sub = (
        "A camera on a microcontroller has to decide alone. We distil a large ResNet50 into a "
        f"{deployed} student, squeeze it to 8 bit integers, and measure whether its confidence "
        "stays honest at every step."
    )
    st.markdown(
        '<section class="hero"><span class="glow a"></span><span class="glow b"></span>'
        '<span class="glow c"></span><span class="glow d"></span>'
        f"<h1>{words(HEADLINE, 0, 70, ('#ffffff', '#9b9b9b'))}</h1>"
        f'<p class="sub">{words(sub, 450, 18)}</p>'
        '<div class="actions"><a class="btn primary" href="try" target="_self">Try it on a photo</a>'
        '<a class="btn secondary" href="models" target="_self">See the results</a></div>'
        f'<p class="proof">{seed_line(rows)}. The Wake Vision test split stays sealed</p>'
        + (_browser(root, item, sizes) if item is not None else "")
        + "</section>",
        unsafe_allow_html=True,
    )  # fmt: skip
    steps = footprint(rows, REFERENCE, STUDENT, DEPLOYED)
    if steps:
        t, s, d = steps
        cards = [
            ("1", "Teacher", _size(t["size_kb"]),
             f"ResNet50 at 224 px, {_params(t['params'])}. Accurate, far too big for a chip", ""),
            ("2", "Distil", "Soft labels",
             ("The student learns from the teacher’s softened probabilities as well as the "
              "true label. Temperature and weight are provisional until the sweep"), ""),
            ("3", "Student", _size(s["size_kb"]),
             f"MobileNetV1 at width 0.25 and 96 px, {_params(s['params'])} in 32 bit floats", ""),
            ("4", "INT8 on device", _size(d["size_kb"]),
             "The same network in 8 bit integers. This is the file we evaluate", " hl"),
        ]  # fmt: skip
        st.markdown(
            f'<h2 class="section-title">From a {_size(t["size_kb"])} teacher to a '
            f"{_size(d['size_kb'])} file, {shrink(steps):,.0f} times smaller</h2>"
            '<div class="steps">'
            + "".join(
                f'<div class="step{hl}"><span class="n">{n}</span><h3>{h}</h3>'
                f'<div class="big">{big}</div><p>{html.escape(p)}</p></div>'
                for n, h, big, p, hl in cards
            )
            + "</div>",
            unsafe_allow_html=True,
        )
    tag = "A tiny model will be wrong sometimes\nIt should know when it is"
    n = len(tag.split())
    spans = []
    for k, word in enumerate(tag.replace("\n", " \n ").split(" ")):
        if word == "\n":
            spans.append("<br>")
            continue
        r0, r1 = 20 + 40 * k // n, 30 + 40 * k // n
        spans.append(
            f'<span class="rw" style="--r0:entry {r0}%;--r1:cover {r1}%">{word} </span>'
        )
    st.markdown(
        f'<section class="tagline"><h2>{"".join(spans)}</h2></section>',
        unsafe_allow_html=True,
    )
