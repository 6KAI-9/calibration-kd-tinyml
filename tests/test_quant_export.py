"""Task 1.7: `src/quant/export.py` — TFLite post-training INT8, int8 in/out (§11.1).

Exercised on the real student (untrained, seeded): conversion must be pure INT8, the
int8 runner must quantize inputs and dequantize outputs correctly (checked against the
float model), conversion must be byte-deterministic, and the exported artifact must carry
§8.1 naming plus the provenance a result needs.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from functools import cache
from pathlib import Path
from types import ModuleType

import keras
import numpy as np
import pytest

from src.models.student import build_student
from src.quant import export

OPS_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "test_tflite_ops.py"
RES = 96


@cache
def _ops() -> ModuleType:
    spec = importlib.util.spec_from_file_location("tflite_ops_for_export", OPS_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _images(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=(n, RES, RES, 3)).astype(np.float32)


@cache
def _converted() -> bytes:
    return export.convert_int8(build_student("softmax", seed=0), _images(16, 0))


def test_conversion_is_pure_int8() -> None:
    report = _ops().op_report(_converted())
    assert report.flex_or_custom_ops == []
    assert report.float_tensors == []
    assert "DEQUANTIZE" not in report.op_names
    assert report.input_dtype == np.int8 and report.output_dtype == np.int8


def _brightness_model() -> keras.Model:
    """p(class 1) = sigmoid(-12c) for an image of constant value c — input-sensitive,
    unlike the untrained student, whose softmax is 0.5 for every input."""
    inputs = keras.Input((RES, RES, 3))
    pooled = keras.layers.GlobalAveragePooling2D()(inputs)
    kernel = keras.initializers.Constant([[2.0, -2.0]] * 3)
    logits = keras.layers.Dense(2, kernel_initializer=kernel)(pooled)
    return keras.Model(inputs, keras.layers.Softmax()(logits))


def test_int8_runner_tracks_the_float_model() -> None:
    """A runner that skipped input quantization or output dequantization would be far off."""
    model = _brightness_model()
    levels = np.linspace(-0.9, 0.9, 9, dtype=np.float32)
    images = np.broadcast_to(levels[:, None, None, None], (9, RES, RES, 3)).copy()
    float_probs = model.predict(images, verbose=0)
    assert np.ptp(float_probs[:, 1]) > 0.9  # guard: the comparison is not vacuous
    int8_probs = export.run_int8(export.convert_int8(model, images), images)
    assert int8_probs.shape == (9, 2) and int8_probs.dtype == np.float32
    np.testing.assert_allclose(int8_probs, float_probs, atol=0.03)


def test_conversion_is_byte_deterministic() -> None:
    again = export.convert_int8(build_student("softmax", seed=0), _images(16, 0))
    assert again == _converted()


def test_artifact_stem_follows_the_naming_rule() -> None:
    assert export.artifact_stem("c4", 1, "full_int8", "cleanrep") == (
        "c4_s1_full_int8_cleanrep"
    )
    with pytest.raises(ValueError, match="precision"):
        export.artifact_stem("c4", 1, "fp16", "cleanrep")
    with pytest.raises(ValueError, match="rep"):
        export.artifact_stem("c4", 1, "int8", "testrep")


def test_export_writes_the_flatbuffer_and_its_provenance(tmp_path: Path) -> None:
    positions = np.array([7, 2, 11])
    path = export.write_artifact(
        _converted(), tmp_path, cell="baseline", seed=1, precision="int8",
        rep="cleanrep", rep_positions=positions, manifest_sha256="a" * 64,
    )  # fmt: skip
    assert path == tmp_path / "baseline_s1_int8_cleanrep.tflite"
    assert path.read_bytes() == _converted()
    prov = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert prov["cell"] == "baseline" and prov["seed"] == 1
    assert prov["precision"] == "int8" and prov["rep"] == "cleanrep"
    assert prov["rep_positions"] == [7, 2, 11]
    assert prov["manifest_sha256"] == "a" * 64
    assert len(prov["git_commit"]) == 40 and prov["tf_version"]
    assert prov["size_bytes"] == path.stat().st_size
