"""Inference loads models without their training loss (2026-11-10: C1's export could not load KDLoss).

A KD student is compiled with ``KDLoss`` and a Teacher B with ``FocalLoss``. Inference never needs
the loss, so every inference path loads through ``load_for_inference`` (``compile=False``).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
INFERENCE_MODULES = (
    "evaluate.py",
    "evaluate_teacher.py",
    "logit_cache.py",
    "quant/export.py",
)


@pytest.fixture
def kd_compiled(tmp_path: Path) -> Path:
    import keras

    from src.losses.focal import FocalLoss
    from src.losses.kd import KDLoss

    x = keras.Input((4,))
    model = keras.Model(
        x, keras.layers.Dense(2, activation="softmax", name="logits")(x)
    )
    model.compile(optimizer="adam", loss=KDLoss(temperature=4.0, lambda_kd=0.5))
    path = tmp_path / "c1_s1_fp32.keras"
    model.save(path)
    model.compile(optimizer="adam", loss=FocalLoss(gamma=2.0))
    model.save(tmp_path / "teacher_b_s1_fp32.keras")
    return path


def _child(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=False,
        env={"PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": "-1", "PATH": "/usr/bin:/bin",
             "HOME": str(Path.home())},
    )  # fmt: skip


def test_a_fresh_process_loads_kd_and_focal_models_for_inference(
    kd_compiled: Path,
) -> None:
    for name in ("c1_s1_fp32.keras", "teacher_b_s1_fp32.keras"):
        done = _child(
            "from src.models.io import load_for_inference; "
            f"m = load_for_inference({str(kd_compiled.parent / name)!r}); print(m.output_shape)"
        )
        assert done.returncode == 0, done.stderr[-1500:]
        assert "(None, 2)" in done.stdout


def test_the_plain_load_is_what_failed(kd_compiled: Path) -> None:
    """Guards the test above: without the helper, a fresh process cannot load the model."""
    done = _child(f"import keras; keras.saving.load_model({str(kd_compiled)!r})")
    assert done.returncode != 0 and "KDLoss" in done.stderr


@pytest.mark.parametrize("module", INFERENCE_MODULES)
def test_no_inference_module_loads_models_directly(module: str) -> None:
    text = (REPO / "src" / module).read_text("utf-8")
    assert "keras.saving.load_model(" not in text, module
