"""P0 converter op-support check on an UNTRAINED student (ROADMAP §11.4, Gate 0).

Builds MobileNetV1 x0.25 @ 96x96 with random weights, attaches each evidential head variant,
converts with TFLite post-training INT8 restricted to ``TFLITE_BUILTINS_INT8`` (int8 in/out),
and inspects the result: Flex/custom ops, float tensors, DEQUANTIZE, and one real invoke.

This answers op support only. Dynamic ranges and the ΔECE between variants need a trained
model and real logits — that is P3 task 3.10, not this script.

Exit code 0 iff both variants are pure INT8.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.evidential_head import VARIANTS, attach_head

RES = 96
WIDTH = 0.25
NUM_CLASSES = 2
REP_SAMPLES = 300  # §11.1
SEED = 0


@dataclass(frozen=True)
class OpReport:
    """What the converted flatbuffer contains, as checked by Gate 0."""

    op_names: list[str]
    flex_or_custom_ops: list[str]
    float_tensors: list[str]
    input_dtype: type
    output_dtype: type
    output_quantization: tuple[float, int]
    invoked_output_shape: tuple[int, ...]
    size_bytes: int


def build_untrained(variant: str) -> keras.Model:
    """MobileNetV1 x0.25 @ 96x96x3, random weights, with the given evidential head."""
    keras.utils.set_random_seed(SEED)
    backbone = keras.applications.MobileNet(
        input_shape=(RES, RES, 3), alpha=WIDTH, include_top=False, weights=None
    )
    return attach_head(backbone.input, backbone.output, NUM_CLASSES, variant)


def _representative_data() -> Iterator[list[np.ndarray]]:
    """Random images in the §6.2 [-1, 1] range — adequate for op support only."""
    rng = np.random.default_rng(SEED)
    for _ in range(REP_SAMPLES):
        yield [rng.uniform(-1.0, 1.0, size=(1, RES, RES, 3)).astype(np.float32)]


def convert_variant(variant: str) -> bytes:
    """Convert the untrained model for ``variant`` to a full-integer INT8 flatbuffer."""
    converter = tf.lite.TFLiteConverter.from_keras_model(build_untrained(variant))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = _representative_data
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def op_report(tflite_model: bytes) -> OpReport:
    """Inspect ops and tensors of a flatbuffer and run it once on a zero input.

    Default delegates are disabled so the op list is the converted graph itself, not one
    where XNNPACK has folded ops into opaque ``DELEGATE`` nodes.
    """
    interpreter = tf.lite.Interpreter(
        model_content=tflite_model,
        experimental_op_resolver_type=(
            tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        ),
    )
    interpreter.allocate_tensors()
    op_names = [op["op_name"] for op in interpreter._get_ops_details()]
    flex_or_custom = [n for n in op_names if n.startswith("Flex") or n == "CUSTOM"]
    float_tensors = [
        t["name"]
        for t in interpreter.get_tensor_details()
        if t["dtype"] in (np.float32, np.float16, np.float64)
    ]
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    interpreter.set_tensor(inp["index"], np.zeros(inp["shape"], dtype=inp["dtype"]))
    interpreter.invoke()
    scale, zero_point = out["quantization"]
    return OpReport(
        op_names=op_names,
        flex_or_custom_ops=flex_or_custom,
        float_tensors=float_tensors,
        input_dtype=inp["dtype"],
        output_dtype=out["dtype"],
        output_quantization=(float(scale), int(zero_point)),
        invoked_output_shape=tuple(interpreter.get_tensor(out["index"]).shape),
        size_bytes=len(tflite_model),
    )


def main() -> int:
    """Convert both variants and report whether each is pure INT8."""
    print(f"tf {tf.__version__}")
    ok = True
    for variant in VARIANTS:
        report = op_report(convert_variant(variant))
        pure = (
            not report.flex_or_custom_ops
            and not report.float_tensors
            and "DEQUANTIZE" not in report.op_names
            and report.input_dtype == np.int8
            and report.output_dtype == np.int8
        )
        ok &= pure
        print(
            f"{variant}: {'PURE INT8' if pure else 'NOT PURE INT8'}  "
            f"size={report.size_bytes} B  ops={sorted(set(report.op_names))}"
        )
        if report.flex_or_custom_ops:
            print(f"  flex/custom: {report.flex_or_custom_ops}")
        if report.float_tensors:
            print(f"  float tensors: {report.float_tensors}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
