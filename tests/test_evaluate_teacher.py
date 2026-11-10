"""Streaming teacher evaluation, its report helpers, and the Gate 2 noise floor."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import zipfile
from functools import cache
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import tensorflow as tf

from src import evaluate_teacher
from src.models import teachers
from src.results import load_result
from tests.test_loader import _fixture, _manifest

pytestmark = pytest.mark.heavy

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
VAL_0 = "data/validation-00000-of-00011.parquet"


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"{name}_script", SCRIPTS / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@cache
def _report() -> ModuleType:
    return _script("teacher_report")


@cache
def _floor() -> ModuleType:
    return _script("ece_noise_floor")


@pytest.fixture(scope="module")
def artifact(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("teacher") / "teacher_a_s1_fp32.keras"
    teachers.build_teacher(seed=1, weights=None, mixed_precision=False).save(path)
    return path


def test_wake_vision_split_is_streamed_and_scored(
    artifact: Path, tmp_path: Path
) -> None:
    manifest = _manifest(
        _fixture(tmp_path, {VAL_0: ([10, 90, 170, 250], [0, 1, 0, 1])})
    )
    out = tmp_path / "results"
    path = evaluate_teacher.evaluate(
        artifact, cell="teacher_a", seed=1, split="wv_validation",
        wv_manifest=manifest, data_dir=tmp_path, out_dir=out, predictions_dir=tmp_path,
    )  # fmt: skip
    result = load_result(path)
    assert path.name == "teacher_a_s1_fp32_wv_validation.json"
    assert result.provenance.cell == "teacher_a" and result.eval.n == 4
    saved = np.load(tmp_path / "teacher_a_s1_fp32_wv_validation_predictions.npz")
    assert saved["labels"].tolist() == [0, 1, 0, 1]
    assert saved["p_person"].shape == (4,)


def test_vww_is_streamed_in_manifest_order(artifact: Path, tmp_path: Path) -> None:
    names = ["a.jpg", "b.jpg", "c.jpg"]
    archive = tmp_path / "val2014.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for i, name in enumerate(names):
            pixels = np.full((32, 32, 3), 60 * i, dtype=np.uint8)
            z.writestr(f"val2014/{name}", tf.io.encode_jpeg(pixels).numpy())
    manifest = tmp_path / "vww.json"
    manifest.write_text(
        json.dumps({"n": 3, "records": {"file_name": names, "label": [1, 0, 1]}})
    )
    path = evaluate_teacher.evaluate(
        artifact, cell="teacher_a", seed=1, split="vww_test",
        vww_manifest=manifest, archive=archive, out_dir=tmp_path / "r", predictions_dir=tmp_path,
    )  # fmt: skip
    assert load_result(path).eval.n == 3
    saved = np.load(tmp_path / "teacher_a_s1_fp32_vww_test_predictions.npz")
    assert saved["labels"].tolist() == [1, 0, 1]


def test_the_seal_holds_here_too(artifact: Path, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        evaluate_teacher.evaluate(
            artifact, cell="teacher_a", seed=1, split="wv_test",
            out_dir=tmp_path, predictions_dir=tmp_path,
        )  # fmt: skip


def test_an_artifact_of_another_seed_is_refused(artifact: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seed 2"):
        evaluate_teacher.evaluate(
            artifact, cell="teacher_a", seed=2, split="wv_validation",
            out_dir=tmp_path, predictions_dir=tmp_path,
        )  # fmt: skip


def test_confusion_matrix_uses_the_metrics_decision_rule() -> None:
    """``p > 0.5`` predicts person, so an exact 0.5 is 'no person', as src.metrics has it."""
    out = _report().confusion_matrix(
        np.array([0.9, 0.5, 0.8, 0.1]), np.array([1, 1, 0, 0])
    )
    assert out == {"tp": 1, "fn": 1, "fp": 1, "tn": 1}


def test_recall_by_size_covers_every_positive() -> None:
    p = np.array([0.9, 0.1, 0.9, 0.9, 0.2])
    y = np.array([1, 1, 1, 1, 0])
    area = np.array([0.01, 0.02, 0.03, 0.5, 0.0])
    out = _report().recall_by_size(p, y, area)
    assert out["n"] == [2, 1, 0, 0, 1]
    assert out["recall"][0] == pytest.approx(0.5)
    assert out["recall"][1] == pytest.approx(1.0)
    assert out["recall"][2] is None


def test_a_person_outside_every_bucket_is_refused() -> None:
    with pytest.raises(ValueError, match="bucket"):
        _report().recall_by_size(np.array([0.9]), np.array([1]), np.array([0.001]))


def test_floor_is_two_independent_ece_noises_at_95_percent() -> None:
    assert _floor().floor_from_sd(0.01) == pytest.approx(1.959964 * math.sqrt(2) * 0.01)


def test_bootstrap_noise_is_zero_when_resampling_cannot_change_anything() -> None:
    p = np.full(50, 0.9)
    y = np.ones(50, dtype=np.int64)
    assert _floor().bootstrap_sd(p, y, resamples=20, seed=0) == pytest.approx(
        0.0, abs=1e-12
    )


def test_bootstrap_noise_shrinks_with_more_images() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 4000)
    y = (rng.uniform(0, 1, 4000) < p).astype(np.int64)
    small = _floor().bootstrap_sd(p[:200], y[:200], resamples=200, seed=0)
    large = _floor().bootstrap_sd(p, y, resamples=200, seed=0)
    assert 0 < large < small
