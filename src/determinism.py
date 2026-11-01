"""GPU determinism flags, set in code before TensorFlow reads them (DECISIONS.md 2026-11-01).

``TF_CUDNN_DETERMINISTIC`` covers cuDNN kernels and ``--xla_gpu_deterministic_ops`` covers XLA:
it excludes non-deterministic kernels and turns off XLA's timing-based autotuning, so a loaded GPU
cannot pick different algorithms. They replace ``enable_op_determinism``, which also serialises
``tf.data`` and disables XLA. The input pipeline does not need it: its seeds are stateless.

``src/__init__.py`` calls ``apply``, so ``python -m src.*`` has the flags before its own
``import tensorflow``; ``scripts/env.sh`` exports them for everything else. What ``enable_op_
determinism`` guarded (an op with no deterministic GPU kernel raises) is only partly kept: XLA
still refuses such an op when it compiles, but nothing refuses one outside XLA. So every new
training configuration must pass ``scripts/verify_training_determinism.py`` (ROADMAP §13.6).
"""

from __future__ import annotations

import os
import sys

CUDNN = "TF_CUDNN_DETERMINISTIC"
XLA = "XLA_FLAGS"
XLA_FLAG = "--xla_gpu_deterministic_ops=true"
_XLA_NAME = XLA_FLAG.split("=")[0]


def apply() -> None:
    """Set both flags, or raise if something contradicts them or it is too late to set them."""
    flags = os.environ.get(XLA, "").split()
    contrary = [f for f in flags if f.split("=")[0] == _XLA_NAME and f != XLA_FLAG]
    if contrary:
        raise RuntimeError(f"{XLA} contains {contrary}; training requires {XLA_FLAG}")
    cudnn = os.environ.get(CUDNN)
    if cudnn not in (None, "1"):
        raise RuntimeError(f"{CUDNN}={cudnn}; training requires {CUDNN}=1")
    if cudnn == "1" and XLA_FLAG in flags:
        return
    if "tensorflow" in sys.modules:
        raise RuntimeError(
            f"{CUDNN} and {XLA_FLAG} must be set before tensorflow is imported: "
            "source scripts/env.sh, or import src first"
        )
    os.environ[CUDNN] = "1"
    if XLA_FLAG not in flags:
        os.environ[XLA] = " ".join([*flags, XLA_FLAG])


def describe() -> dict[str, str]:
    """The flags as a run should record them."""
    return {CUDNN: os.environ.get(CUDNN, ""), XLA: os.environ.get(XLA, "")}
