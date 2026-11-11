"""The three pages. Numbers come from ``model_table.json`` / ``latency.json``, never typed here."""

from __future__ import annotations

import json
import time
from typing import Any

import altair as alt
import streamlit as st

from demo import core, theme
from demo.overview import readout
from demo.theme import COLORS

PAGE = 24


def _chart(chart: Any) -> None:
    st.altair_chart(
        chart.configure(**theme.altair_theme()["config"]),
        width="stretch",
        theme=None,
    )


@st.cache_data
def _json(name: str) -> Any:
    path = core.assets_dir() / name
    return json.loads(path.read_text("utf-8")) if path.is_file() else None


@st.cache_resource
def _classifiers() -> dict[str, core.Classifier]:
    return {s["key"]: core.Classifier(s) for s in core.load_registry()}


@st.cache_data
def _thumb(file: str) -> Any:
    return core.crop_4x3((core.assets_dir() / file).read_bytes())


def _registry() -> list[dict[str, Any]]:
    return core.load_registry()


def _rows() -> dict[str, dict[str, Any]]:
    return {r["key"]: r for r in _json("model_table.json")["models"]}


def _color_scale(keys: list[str], labels: dict[str, str]) -> alt.Scale:
    return alt.Scale(domain=[labels[k] for k in keys], range=[COLORS[k] for k in keys])


@st.cache_data(ttl=30, show_spinner=False)
def _training_active() -> bool:
    return core.training_active()


def _run(spec: dict[str, Any], inputs: dict[int, Any]) -> tuple[float, float]:
    model = _classifiers()[spec["key"]]
    start = time.perf_counter()
    p = model.p_person(inputs[spec["resolution"]])
    return p, (time.perf_counter() - start) * 1000.0


def try_it() -> None:
    """Upload or snap a photo; every model's p(person), latency and size."""
    st.title("Try it")
    st.caption(
        "Every model runs here on one CPU thread through the TFLite runtime. INT8 models are "
        "the deployable ones; the ResNet-50 teacher is the accurate reference, not the "
        "on-device model."
    )
    if _training_active():
        st.warning(
            "A training run is active, so live inference is paused to protect it."
        )
        return
    # One source at a time: with both widgets live, an old webcam snapshot silently won over
    # every later upload, and the camera started as soon as the page opened.
    mode = st.radio("Source", ["Upload a photo", "Webcam snapshot"], horizontal=True)
    if mode == "Upload a photo":
        source = st.file_uploader("Image", type=list(core.UPLOAD_TYPES))
    else:
        source = st.camera_input("Take a snapshot")
    if source is None:
        st.info("Upload a photo or take a webcam snapshot to see what each model says.")
        return
    data = source.getvalue()
    try:
        inputs = {r: core.preprocess(data, r) for r in (96, 224)}
    except ValueError as error:
        st.error(str(error))
        return
    left, right = st.columns([2, 3], gap="large")
    left.image(data, width="stretch")
    rows = _rows()
    blocks = []
    with st.spinner("Running every model on this image"):
        results = [(spec, _run(spec, inputs)) for spec in _registry()]
    for spec, (p, ms) in results:
        row = rows.get(spec["key"], {})
        size = f"{row['size_kb']:,.0f} KB" if row else "size unknown"
        meta = f"{spec['arch']}, {size}, {ms:.1f} ms on this image"
        blocks.append(readout(spec["label"], meta, min(max(p, 0.0), 1.0), spec["key"]))
    right.markdown("".join(blocks), unsafe_allow_html=True)
    right.caption("The white tick marks 0.5: right of it, the model says person.")


def dataset() -> None:
    """Browse a stratified sample of both evaluation sets, every model against the label."""
    st.title("Dataset")
    st.caption(
        "A stratified sample (by label and by whether any model errs), so errors are easy to "
        "find. It is **not representative**: accuracy is on the Models page, from full sets. "
        "Probabilities are the ones the evaluation pipeline produced."
    )
    items = _json("items.json")
    registry = _registry()
    labels = {s["key"]: s["label"] for s in registry}
    c1, c2, c3 = st.columns([2, 2, 3])
    split = c1.selectbox("Set", list(core.SPLITS), format_func=core.SPLITS.get)
    choice = c2.radio("Show", core.FILTERS, horizontal=True)
    keys = c3.multiselect(
        "Models", list(labels), default=list(labels), format_func=labels.get
    )
    if not keys:
        st.info("Pick at least one model.")
        return
    st.markdown(
        '<div class="legend">'
        + " ".join(
            f'<span class="chip"><span style="color:{COLORS[k]}">●</span> {labels[k]}</span>'
            for k in keys
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    shown = core.filter_items(items, split, choice, keys)
    pages = max(1, (len(shown) + PAGE - 1) // PAGE)
    page = st.number_input(f"Page (of {pages}) · {len(shown)} images", 1, pages, 1)
    for start in range(0, PAGE, 4):
        columns = st.columns(4)
        for column, item in zip(columns, shown[(page - 1) * PAGE + start :][:4]):
            truth = "person" if item["label"] == 1 else "no person"
            column.image(_thumb(item["file"]), width="stretch")
            chips = "".join(
                f'<span class="chip {"ok" if core.is_person(item["p"][k]) == (item["label"] == 1) else "bad"}">'
                f'<span style="color:{COLORS[k]}">●</span> {item["p"][k]:.2f}</span>'
                for k in keys
            )
            column.markdown(
                f"<div class='muted'>truth: <b>{truth}</b></div>{chips}",
                unsafe_allow_html=True,
            )
    st.caption(
        "Chip = a model's p(person); green when it agrees with the label at p > 0.5."
    )


def models() -> None:
    """The table, then reliability and recall-by-size figures."""
    st.title("Models")
    table = _json("model_table.json")
    latency = _json("latency.json")
    rows = table["models"]
    st.caption(
        f"{table['note'].capitalize()}. Accuracy, ECE (adaptive, 15 bins) and NLL copied from "
        "`results/*.json`; AUC, reliability and recall by size computed from the same "
        "per-image predictions. Latency: median of 200 single-image runs, one CPU thread"
        + (
            f", on {latency['machine']}."
            if latency
            else " (run `demo.bench` to measure)."
        )
    )
    st.dataframe([_flat(r, latency) for r in rows], hide_index=True, width="stretch")
    st.caption(
        "ResNet-50 rows are the accurate reference, not the on-device model. INT8 sizes are "
        "the deployed flatbuffers. Gate 1's FP32 VWW floor failed on record for the baseline "
        "(see the project's DECISIONS log)."
    )
    split = st.radio(
        "Set", list(core.SPLITS), format_func=core.SPLITS.get, horizontal=True
    )
    labels = {r["key"]: r["label"] for r in rows}
    keys = [r["key"] for r in rows]
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Reliability")
        st.caption(
            "Top-label confidence vs accuracy, 15 equal-width bins. On the diagonal is calibrated."
        )
        _chart(_reliability(rows, split, keys, labels))
    with right:
        st.subheader("Recall by person size (VWW)")
        st.caption(
            "Share of persons found, by the largest person's share of the image."
        )
        _chart(_recall(rows, keys, labels))


def _range(split: dict[str, Any], key: str) -> str:
    spread = split.get("spread")
    if not spread or len(spread["seeds"]) < 2:
        return "one seed"
    lo, hi = spread[key]
    return f"{lo:.4f} to {hi:.4f}"


def _flat(row: dict[str, Any], latency: dict[str, Any] | None) -> dict[str, Any]:
    v, w = row["vww_test"], row["wv_validation"]
    return {
        "Model": row["label"], "Precision": row["precision"],
        "On device": "yes" if row["on_device"]
        else ("no (reference)" if "ResNet" in row["arch"] else "no (FP32 twin)"),
        "VWW acc": round(v["accuracy"], 4), "VWW AUC": round(v["auc"], 4),
        "WV val acc": round(w["accuracy"], 4), "WV val AUC": round(w["auc"], 4),
        "ECE top-label (WV val)": round(w["ece_top_label"], 4),
        "ECE positive (WV val)": round(w["ece_positive_class"], 4),
        "NLL (WV val)": round(w["nll"], 4), "Size KB": round(row["size_kb"], 1),
        "Params": row["params"],
        "Latency ms": round(latency["ms"][row["key"]], 2)
        if latency and row["key"] in latency["ms"] else None,
        "Seeds": row["seeds"],
        "WV val acc, range": _range(w, "accuracy"),
        "ECE top-label, range": _range(w, "ece_top_label"),
    }  # fmt: skip


def _reliability(
    rows: list[dict[str, Any]], split: str, keys: list[str], labels: dict[str, str]
) -> alt.LayerChart:
    data = [{"model": r["label"], **b} for r in rows for b in r[split]["reliability"]]
    scale = _color_scale(keys, labels)
    diagonal = (
        alt.Chart(alt.Data(values=[{"x": 0.5, "y": 0.5}, {"x": 1, "y": 1}]))
        .mark_line(color=theme.MUTED, strokeDash=[4, 4], strokeWidth=1)
        .encode(x="x:Q", y="y:Q")
    )
    base = alt.Chart(alt.Data(values=data)).encode(
        x=alt.X("confidence:Q", scale=alt.Scale(domain=[0.5, 1]), title="confidence"),
        y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0, 1]), title="accuracy"),
        color=alt.Color("model:N", scale=scale, legend=alt.Legend(orient="bottom", columns=2)),
        tooltip=["model:N", alt.Tooltip("confidence:Q", format=".3f"),
                 alt.Tooltip("accuracy:Q", format=".3f"), "n:Q"],
    )  # fmt: skip
    lines = base.mark_line(strokeWidth=2) + base.mark_point(size=64, filled=True)
    return (diagonal + lines).properties(height=360)


def _recall(
    rows: list[dict[str, Any]], keys: list[str], labels: dict[str, str]
) -> alt.Chart:
    data = [
        {"model": r["label"], "size": b, "recall": rec, "n": n}
        for r in rows
        for b, rec, n in zip(r["vww_recall_by_size"]["bucket"], r["vww_recall_by_size"]["recall"],
                             r["vww_recall_by_size"]["n"], strict=True)
    ]  # fmt: skip
    order = rows[0]["vww_recall_by_size"]["bucket"]
    return (
        alt.Chart(alt.Data(values=data))
        .mark_bar(
            cornerRadiusTopLeft=3,
            cornerRadiusTopRight=3,
            stroke=theme.INK,
            strokeWidth=2,
        )
        .encode(
            x=alt.X(
                "size:N",
                sort=order,
                title="largest person, share of image",
                axis=alt.Axis(labelAngle=0),
            ),
            xOffset=alt.XOffset("model:N", sort=[labels[k] for k in keys]),
            y=alt.Y("recall:Q", scale=alt.Scale(domain=[0, 1]), title="recall"),
            color=alt.Color(
                "model:N",
                scale=_color_scale(keys, labels),
                legend=alt.Legend(orient="bottom", columns=2),
            ),
            tooltip=["model:N", "size:N", alt.Tooltip("recall:Q", format=".3f"), "n:Q"],
        )
        .properties(height=360)
    )
