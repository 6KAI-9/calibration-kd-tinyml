"""Free Keras state between test modules: the suite runs inside WSL's 8 GB cap."""

from __future__ import annotations

import gc
import sys
from collections.abc import Iterator

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "heavy: compiles a ResNet-50; make ci runs these in their own process",
    )


def release_keras_memory() -> None:
    """Drop Keras' global graph state, if Keras was loaded at all, then collect."""
    keras = sys.modules.get("keras")
    if keras is not None:
        keras.backend.clear_session()
    gc.collect()


@pytest.fixture(autouse=True, scope="module")
def _release_after_module() -> Iterator[None]:
    yield
    release_keras_memory()
