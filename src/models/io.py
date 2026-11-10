"""Load a saved model for inference only.

Training compiles students with ``KDLoss`` and Teacher B with ``FocalLoss``; inference never needs a
loss, so it loads with ``compile=False`` and a fresh process does not have to import the loss
modules. Custom layers the models are built from (the teacher's ``ImagenetInput``) are registered
here by importing their module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import keras

from src.models import teachers  # noqa: F401  (registers ImagenetInput)


def load_for_inference(path: str | Path) -> Any:
    """The model at ``path``, uncompiled."""
    return keras.saving.load_model(path, compile=False)
