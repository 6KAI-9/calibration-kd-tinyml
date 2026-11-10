"""Task 1.9: `src/evaluate.py` on VWW test — real student stack, real zip, real results file.

The model is input-sensitive by construction: dark images score *person*, bright images do
not. With images dark, bright, bright, dark and labels 1, 0, 1, 1 exactly the third is wrong,
so accuracy 0.75 is hand-derived, and it would read 0.25 with the person index swapped or
another value with labels and images out of order. TF is imported inside helpers so this
module's first failure is the missing unit, not the framework.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src import evaluate
from src.results import load_result

RES = 96
LEVELS = (-0.9, 0.9, 0.9, -0.9)
LABELS = [1, 0, 1, 1]
EXPECTED_ACCURACY = 0.75


def _coco(tmp_path: Path) -> tuple[Path, Path]:
    """A miniature val2014.zip and VWW manifest of four constant-colour JPEGs."""
    import tensorflow as tf

    archive = tmp_path / "val2014.zip"
    names = [f"im{i}.jpg" for i in range(len(LEVELS))]
    with zipfile.ZipFile(archive, "w") as z:
        for name, level in zip(names, LEVELS, strict=True):
            pixel = tf.constant(round((level + 1.0) * 127.5), tf.uint8)
            encoded = tf.io.encode_jpeg(tf.fill([120, 160, 3], pixel), quality=100)
            z.writestr(f"val2014/{name}", encoded.numpy())
    manifest = tmp_path / "vww.json"
    records = {"coco_id": [0, 1, 2, 3], "file_name": names, "label": LABELS}
    manifest.write_text(json.dumps({"n": 4, "records": records}), "utf-8")
    return archive, manifest


@cache
def _brightness_model() -> Any:
    """p(person) = sigmoid(-12c) for an image of constant value c."""
    import keras

    inputs = keras.Input((RES, RES, 3))
    pooled = keras.layers.GlobalAveragePooling2D()(inputs)
    kernel = keras.initializers.Constant([[2.0, -2.0]] * 3)
    logits = keras.layers.Dense(2, kernel_initializer=kernel)(pooled)
    return keras.Model(inputs, keras.layers.Softmax()(logits))


def _calibration() -> np.ndarray:
    levels = np.linspace(-0.9, 0.9, 9, dtype=np.float32)
    return np.broadcast_to(levels[:, None, None, None], (9, RES, RES, 3)).copy()


def test_images_match_the_shared_preprocessing_in_manifest_order(
    tmp_path: Path,
) -> None:
    from src.data import loader, vww

    archive, manifest = _coco(tmp_path)
    test_set = vww.read_vww_manifest(manifest)
    images = evaluate.load_images(test_set, archive, RES)
    assert images.shape == (4, RES, RES, 3) and images.dtype == np.float32
    expected = [
        loader.preprocess(raw, RES).numpy()
        for raw in vww.iter_image_bytes(archive, test_set.file_names)
    ]
    np.testing.assert_array_equal(images, np.stack(expected))


def test_fp32_artifact_yields_a_valid_result(tmp_path: Path) -> None:
    archive, manifest = _coco(tmp_path)
    artifact = tmp_path / "baseline_s1_fp32.keras"
    _brightness_model().save(artifact)
    path = evaluate.evaluate_artifact(
        artifact, cell="baseline", seed=1, manifest=manifest, archive=archive,
        out_dir=tmp_path / "results",
    )  # fmt: skip
    assert path == tmp_path / "results" / "baseline_s1_fp32_vww_test.json"
    result = load_result(path)
    assert result.eval.split == "vww_test" and result.eval.n == 4
    assert result.eval.baseline == "none"
    assert result.provenance.precision == "fp32" and result.provenance.rep is None
    expected_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert result.provenance.manifest_sha256 == expected_sha
    assert result.metrics.accuracy == pytest.approx(EXPECTED_ACCURACY)
    assert result.metrics.size_kb is None and result.metrics.arena_kb is None


def _int8_artifact(tmp_path: Path, *, seed: int = 1) -> Path:
    from src.quant import export

    return export.write_artifact(
        export.convert_int8(_brightness_model(), _calibration()),
        tmp_path, cell="baseline", seed=seed, precision="int8", rep="cleanrep",
        rep_positions=np.arange(9), manifest_sha256="a" * 64,
    )  # fmt: skip


def test_int8_artifact_yields_a_valid_result_with_its_footprint(tmp_path: Path) -> None:
    archive, manifest = _coco(tmp_path)
    artifact = _int8_artifact(tmp_path)
    path = evaluate.evaluate_artifact(
        artifact, cell="baseline", seed=1, manifest=manifest, archive=archive,
        out_dir=tmp_path / "results",
    )  # fmt: skip
    assert path.name == "baseline_s1_int8_cleanrep_vww_test.json"
    result = load_result(path)
    assert result.provenance.precision == "int8"
    assert result.provenance.rep == "cleanrep"
    assert result.metrics.accuracy == pytest.approx(EXPECTED_ACCURACY)
    assert result.metrics.size_kb == pytest.approx(artifact.stat().st_size / 1000)
    assert result.metrics.arena_kb is not None and result.metrics.arena_kb > 0


def test_artifact_claiming_another_seed_is_refused(tmp_path: Path) -> None:
    archive, manifest = _coco(tmp_path)
    artifact = _int8_artifact(tmp_path, seed=2)
    with pytest.raises(ValueError, match="seed"):
        evaluate.evaluate_artifact(
            artifact, cell="baseline", seed=1, manifest=manifest, archive=archive,
            out_dir=tmp_path,
        )  # fmt: skip


# --- Wake Vision validation: recorded at P1, not gated ---


def _wake_vision(tmp_path: Path) -> dict[str, Any]:
    """Validation shard with the same four images and labels, as lossless PNGs."""
    from tests.test_loader import _fixture, _manifest

    values = [round((level + 1.0) * 127.5) for level in LEVELS]
    val = "data/validation-00000-of-00011.parquet"
    return _manifest(_fixture(tmp_path, {val: (values, LABELS)}))


def test_wake_vision_validation_yields_a_valid_result(tmp_path: Path) -> None:
    from src.train import manifest_sha256

    manifest = _wake_vision(tmp_path)
    artifact = tmp_path / "baseline_s1_fp32.keras"
    _brightness_model().save(artifact)
    path = evaluate.evaluate_artifact(
        artifact, cell="baseline", seed=1, split="wv_validation", wv_manifest=manifest,
        data_dir=tmp_path, out_dir=tmp_path / "results",
    )  # fmt: skip
    assert path == tmp_path / "results" / "baseline_s1_fp32_wv_validation.json"
    result = load_result(path)
    assert result.eval.split == "wv_validation" and result.eval.n == 4
    assert result.provenance.manifest_sha256 == manifest_sha256(manifest)
    assert result.metrics.accuracy == pytest.approx(EXPECTED_ACCURACY)


def test_int8_scores_wake_vision_validation_too(tmp_path: Path) -> None:
    path = evaluate.evaluate_artifact(
        _int8_artifact(tmp_path), cell="baseline", seed=1, split="wv_validation",
        wv_manifest=_wake_vision(tmp_path), data_dir=tmp_path,
        out_dir=tmp_path / "results",
    )  # fmt: skip
    assert path.name == "baseline_s1_int8_cleanrep_wv_validation.json"
    assert load_result(path).metrics.accuracy == pytest.approx(EXPECTED_ACCURACY)


# --- the seal: evaluate.py is an ordinary caller until P5 ---


@pytest.mark.parametrize("split", ["wv_test", "wv_test_lighting_dark"])
def test_evaluate_reading_a_sealed_split_raises(tmp_path: Path, split: str) -> None:
    """The artifact is never opened: the refusal comes before any score could exist."""
    with pytest.raises(RuntimeError, match="sealed"):
        evaluate.evaluate_artifact(
            tmp_path / "baseline_s1_fp32.keras", cell="baseline", seed=1, split=split,
            out_dir=tmp_path,
        )  # fmt: skip
    assert not list(tmp_path.iterdir())


def test_the_evaluate_cli_reaching_wv_test_raises(tmp_path: Path) -> None:
    argv = ["x.keras", "--cell", "baseline", "--seed", "1", "--split", "wv_test"]
    with pytest.raises(RuntimeError, match="sealed"):
        evaluate.main([*argv, "--out", str(tmp_path)])


def test_unknown_artifact_type_is_refused(tmp_path: Path) -> None:
    archive, manifest = _coco(tmp_path)
    with pytest.raises(ValueError, match="suffix"):
        evaluate.evaluate_artifact(
            tmp_path / "model.onnx", cell="baseline", seed=1, manifest=manifest,
            archive=archive, out_dir=tmp_path,
        )  # fmt: skip


@pytest.mark.parametrize("kind", ["fp32", "int8"])
def test_per_image_predictions_are_saved_beside_the_artifact(
    tmp_path: Path, kind: str
) -> None:
    """The demo and the AUC column read these; they must score to the results file."""
    archive, manifest = _coco(tmp_path)
    if kind == "fp32":
        artifact = tmp_path / "baseline_s1_fp32.keras"
        _brightness_model().save(artifact)
    else:
        artifact = _int8_artifact(tmp_path)
    path = evaluate.evaluate_artifact(
        artifact, cell="baseline", seed=1, manifest=manifest, archive=archive,
        out_dir=tmp_path / "results",
    )  # fmt: skip
    saved = np.load(artifact.parent / f"{artifact.stem}_vww_test_predictions.npz")
    assert saved["p_person"].shape == saved["labels"].shape == (4,)
    accuracy = float(np.mean((saved["p_person"] > 0.5) == (saved["labels"] == 1)))
    assert accuracy == pytest.approx(load_result(path).metrics.accuracy)
