"""The demo's logic, without Streamlit. Runs in the demo venv on native Windows:

    uv run --project demo pytest demo/tests -q

Tests that need ``artifacts/demo/`` (built by ``scripts/build_demo_assets.py``) skip when it is
absent, so the pure logic stays testable on a fresh checkout.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from demo import core

ASSETS = core.ASSETS
BUILT = (ASSETS / "models.json").is_file()
needs_assets = pytest.mark.skipif(not BUILT, reason="artifacts/demo not built yet")


def _jpeg(rgb: tuple[int, int, int], size: tuple[int, int] = (64, 40)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, rgb).save(buffer, "JPEG", quality=95)
    return buffer.getvalue()


def test_preprocess_maps_a_constant_image_to_its_value_in_minus_one_one() -> None:
    x = core.preprocess(_jpeg((255, 0, 128)), 96)
    assert x.shape == (96, 96, 3) and x.dtype == np.float32
    np.testing.assert_allclose(x[48, 48], [1.0, -1.0, 128 / 127.5 - 1], atol=0.02)
    assert x.min() >= -1.0 and x.max() <= 1.0


def test_preprocess_applies_the_exif_rotation() -> None:
    buffer = io.BytesIO()
    image = Image.new("RGB", (60, 20), (0, 0, 0))
    image.paste((255, 255, 255), (0, 0, 30, 20))  # left half white
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90° clockwise on display
    image.save(buffer, "JPEG", exif=exif, quality=95)
    x = core.preprocess(buffer.getvalue(), 96)
    assert x[5, 48, 0] > 0.5 and x[90, 48, 0] < -0.5  # white half is now on top


def test_a_file_that_is_not_an_image_is_refused() -> None:
    with pytest.raises(ValueError, match="image"):
        core.preprocess(b"not an image", 96)


def test_filters() -> None:
    items = [
        {"split": "vww_test", "label": 1, "p": {"a": 0.9, "b": 0.2}},
        {"split": "vww_test", "label": 0, "p": {"a": 0.1, "b": 0.3}},
        {"split": "wv_validation", "label": 1, "p": {"a": 0.9, "b": 0.9}},
    ]
    assert len(core.filter_items(items, "vww_test", "All", ["a", "b"])) == 2
    assert [
        i["label"] for i in core.filter_items(items, "vww_test", "Persons", ["a"])
    ] == [1]
    assert [
        i["label"] for i in core.filter_items(items, "vww_test", "No person", ["a"])
    ] == [0]
    assert len(core.filter_items(items, "vww_test", "Errors", ["a"])) == 0
    assert len(core.filter_items(items, "vww_test", "Errors", ["a", "b"])) == 1
    with pytest.raises(ValueError):
        core.filter_items(items, "vww_test", "Nope", ["a"])


def test_decision_rule_matches_src_metrics() -> None:
    assert core.is_person(0.51) and not core.is_person(0.5)


@needs_assets
def test_pil_preprocessing_stays_close_to_the_project_pipeline() -> None:
    """The live path resizes with PIL; the evaluated one with TF's antialiased bilinear."""
    ref = np.load(ASSETS / "parity.npz")
    for key, resolution in (("x96", 96), ("x224", 224)):
        ours = np.stack(
            [core.preprocess(r, resolution) for r in core.parity_images(ref)]
        )
        gap = np.abs(ours - ref[key])
        assert gap.mean() < core.PREPROCESS_MEAN_GAP, (key, float(gap.mean()))


@needs_assets
def test_every_registered_model_loads_and_gives_a_probability() -> None:
    ref = np.load(ASSETS / "parity.npz")
    for spec in core.load_registry():
        model = core.Classifier(spec)
        x = ref["x224"][0] if spec["resolution"] == 224 else ref["x96"][0]
        p = model.p_person(x)
        assert 0.0 <= p <= 1.0, spec["key"]


@needs_assets
def test_live_int8_matches_the_evaluated_prediction_on_the_same_input() -> None:
    """Same input tensor as the evaluator saw ⇒ same INT8 output, up to one quantization step."""
    ref = np.load(ASSETS / "parity.npz")
    items = json.loads((ASSETS / "items.json").read_text("utf-8"))
    first32 = [i for i in items if i["split"] == "vww_test"][:32]
    for spec in core.load_registry():
        if spec["precision"] != "INT8":
            continue
        model = core.Classifier(spec)
        for x, item in zip(ref["x96"], first32, strict=True):
            assert model.p_person(x) == pytest.approx(
                item["p"][spec["key"]], abs=1 / 255
            )


def test_training_check_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    assert core.training_active() in (True, False)


def test_assets_dir_can_be_overridden(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CKD_DEMO_ASSETS", str(tmp_path))
    assert core.assets_dir() == tmp_path


@pytest.mark.parametrize("size", [(64, 40), (40, 64), (80, 60)])
def test_thumbnails_are_centre_cropped_to_four_by_three(size: tuple[int, int]) -> None:
    image = core.crop_4x3(_jpeg((10, 200, 30), size))
    height, width = image.shape[:2]
    assert abs(width / height - 4 / 3) < 0.05
    assert image.shape[2] == 3


def test_wsl_vm_detection_reads_the_windows_task_list() -> None:
    """The check must not boot WSL (8 GB) just to ask whether training runs."""
    running = '"Image Name","PID"\n"vmmemWSL","4412"\n'
    stopped = "INFO: No tasks are running which match the specified criteria.\n"
    assert core.wsl_vm_running(running) is True
    assert core.wsl_vm_running(stopped) is False


def test_uploads_accept_the_formats_phones_and_browsers_produce() -> None:
    assert {"jpg", "jpeg", "png", "webp", "bmp", "gif"} <= set(core.UPLOAD_TYPES)
