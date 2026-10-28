"""Acceptance tests for ROADMAP §11.4 (P0 half) / §13.1 row 6 / Gate 0 "Op support".

Untrained MobileNetV1 x0.25 @ 96x96 with each evidential head variant must convert to pure
INT8 TFLite: int8 in/out, no SELECT_TF_OPS (Flex) or custom ops, no float tensors. Random
weights answer op support correctly; they cannot answer ranges or ECE (that is P3, §3.10).
"""

from __future__ import annotations

import importlib.util
import sys
from functools import cache
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "test_tflite_ops.py"
VARIANTS = ["full_int8", "boundary_int8"]


@cache
def _ops() -> ModuleType:
    spec = importlib.util.spec_from_file_location("tflite_ops_script", SCRIPT)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return module


@cache
def _report(variant: str):
    ops = _ops()
    return ops.op_report(ops.convert_variant(variant))


@pytest.mark.parametrize("variant", VARIANTS)
def test_tflite_ops_no_select_tf_ops(variant: str) -> None:
    report = _report(variant)
    assert report.flex_or_custom_ops == []
    assert "DELEGATE" not in report.op_names, (
        "inspect the raw graph, not a delegated one"
    )


@pytest.mark.parametrize("variant", VARIANTS)
def test_tflite_ops_pure_int8(variant: str) -> None:
    report = _report(variant)
    assert report.float_tensors == []
    assert "DEQUANTIZE" not in report.op_names
    assert report.input_dtype == np.int8
    assert report.output_dtype == np.int8


@pytest.mark.parametrize("variant", VARIANTS)
def test_tflite_model_runs(variant: str) -> None:
    report = _report(variant)
    assert report.invoked_output_shape == (1, 2)


def test_full_int8_keeps_alpha_over_s_in_graph() -> None:
    """full_int8 must quantize the alpha/S chain itself — not silently stop at evidence."""
    full, boundary = _report("full_int8"), _report("boundary_int8")
    assert "SUM" in full.op_names
    assert {"DIV"} & set(full.op_names) or {"MUL"} & set(full.op_names)
    assert "SUM" not in boundary.op_names


def test_boundary_output_is_dequantizable() -> None:
    """The host needs a real scale and zero point to dequantize evidence (§11.2)."""
    scale, zero_point = _report("boundary_int8").output_quantization
    assert scale > 0
    assert -128 <= zero_point <= 127
