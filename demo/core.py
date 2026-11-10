"""The demo's logic, free of Streamlit and of TensorFlow, so it runs on native Windows.

Every model is a TFLite file under ``artifacts/demo/models`` (``scripts/build_demo_assets.py``),
run with the LiteRT runtime on one CPU thread. INT8 models are quantized and dequantized exactly as
``src.quant.export.run_int8`` does. The live path decodes and resizes with PIL; the evaluated path
used TF's antialiased bilinear resize, and ``demo/tests`` bounds the gap on real images. The
decision rule is ``src.metrics``': ``p > 0.5`` predicts person.
"""

from __future__ import annotations

import io
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps, UnidentifiedImageError

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "artifacts" / "demo"
PERSON = 1
FILTERS = ("All", "Persons", "No person", "Errors")
SPLITS = {
    "vww_test": "VWW test (COCO minival)",
    "wv_validation": "Wake Vision validation",
}
PREPROCESS_MEAN_GAP = 0.02  # mean |PIL - TF| per input value in [-1, 1]
TRAINING = r"src\.train|run_kd_chain"


def assets_dir() -> Path:
    """``artifacts/demo``, or ``CKD_DEMO_ASSETS`` when set."""
    return Path(os.environ.get("CKD_DEMO_ASSETS", ASSETS))


def is_person(p_person: float) -> bool:
    """The project's decision rule."""
    return p_person > 0.5


def preprocess(data: bytes, resolution: int) -> np.ndarray:
    """Encoded image → ``float32 [r, r, 3]`` in ``[-1, 1]``, phone rotation applied."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("could not read this file as an image") from error
    resized = rgb.resize((resolution, resolution), Image.Resampling.BILINEAR)
    x = np.asarray(resized, np.float32) / 127.5 - 1.0
    return np.clip(x, -1.0, 1.0)


def crop_4x3(data: bytes) -> np.ndarray:
    """Encoded image → centre crop at 4:3, ``uint8 [H, W, 3]``, so a grid's rows line up."""
    with Image.open(io.BytesIO(data)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    width, height = rgb.size
    if width * 3 > height * 4:  # too wide: trim the sides
        new = round(height * 4 / 3)
        box = ((width - new) // 2, 0, (width - new) // 2 + new, height)
    else:  # too tall: trim top and bottom
        new = round(width * 3 / 4)
        box = (0, (height - new) // 2, width, (height - new) // 2 + new)
    return np.asarray(rgb.crop(box))


def parity_images(ref: Any) -> list[bytes]:
    """The encoded images stored flat in ``parity.npz``."""
    flat, offsets = ref["raw_bytes"], ref["raw_offsets"]
    return [flat[a:b].tobytes() for a, b in itertools.pairwise(offsets)]


def load_registry(root: Path | None = None) -> list[dict[str, Any]]:
    """Every model the builder wrote, in table order."""
    base = root or assets_dir()
    models: list[dict[str, Any]] = json.loads((base / "models.json").read_text("utf-8"))
    for spec in models:
        spec["path"] = base / spec["file"]
    return models


class Classifier:
    """One TFLite model on one CPU thread."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self.resolution = int(spec["resolution"])
        self._it = Interpreter(model_path=str(spec["path"]), num_threads=1)
        self._it.allocate_tensors()
        self._in = self._it.get_input_details()[0]
        self._out = self._it.get_output_details()[0]

    def p_person(self, x: np.ndarray) -> float:
        """p(person) for one preprocessed image."""
        if self._in["dtype"] == np.int8:
            scale, zero = self._in["quantization"]
            q = np.round(x / scale + zero).clip(-128, 127).astype(np.int8)
            self._it.set_tensor(self._in["index"], q[None])
        else:
            self._it.set_tensor(self._in["index"], x[None].astype(np.float32))
        self._it.invoke()
        raw = self._it.get_tensor(self._out["index"])[0]
        if self._out["dtype"] == np.int8:
            scale, zero = self._out["quantization"]
            raw = (raw.astype(np.float32) - np.float32(zero)) * np.float32(scale)
        return float(raw[PERSON])


def latency_ms(model: Classifier, runs: int = 200, warmup: int = 20) -> float:
    """Median single-image latency on one thread, input already preprocessed."""
    x = np.zeros((model.resolution, model.resolution, 3), np.float32)
    for _ in range(warmup):
        model.p_person(x)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model.p_person(x)
        times.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times))


def filter_items(
    items: list[dict[str, Any]], split: str, choice: str, keys: list[str]
) -> list[dict[str, Any]]:
    """Items of ``split`` passing ``choice``; 'Errors' means any of ``keys`` is wrong."""
    if choice not in FILTERS:
        raise ValueError(f"unknown filter {choice!r}; expected one of {FILTERS}")

    def wrong(item: dict[str, Any]) -> bool:
        return any(is_person(item["p"][k]) != (item["label"] == 1) for k in keys)

    tests = {
        "All": lambda i: True,
        "Persons": lambda i: i["label"] == 1,
        "No person": lambda i: i["label"] == 0,
        "Errors": wrong,
    }
    return [i for i in items if i["split"] == split and tests[choice](i)]


UPLOAD_TYPES = ("jpg", "jpeg", "png", "webp", "bmp", "gif")


def wsl_vm_running(tasklist_csv: str) -> bool:
    """Whether Windows' task list shows the WSL virtual machine (``vmmemWSL`` or ``vmmem``)."""
    return any(
        line.split(",")[0].strip('"').lower() in {"vmmemwsl", "vmmem"}
        for line in tasklist_csv.splitlines()
    )


def training_active() -> bool:
    """True if a training process runs in WSL (or here, on Linux). Never raises.

    On Windows it asks WSL only when the WSL VM is already up: calling ``wsl.exe`` on a stopped
    VM would boot it (seconds, and gigabytes of RAM) on every rerun of the page.
    """
    try:
        if sys.platform == "win32":
            wsl = shutil.which("wsl.exe")
            if wsl is None:
                return False
            tasks = subprocess.run(
                ["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True,
                timeout=3, check=False,
            )  # fmt: skip
            if not wsl_vm_running(tasks.stdout):
                return False
            command = [wsl, "-e", "pgrep", "-f", TRAINING]
        else:
            command = ["pgrep", "-f", TRAINING]
        done = subprocess.run(command, capture_output=True, timeout=3, check=False)
        return done.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
