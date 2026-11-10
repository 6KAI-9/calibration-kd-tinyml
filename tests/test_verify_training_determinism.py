"""The two-process training check (§13.6): the parts that decide its verdict.

Its real run needs the shards and is ``make determinism``. What can be wrong without any training
is tested here: the subset it trains on and how it reads the digests. The check must also be able
to fail, so a seed that changes nothing is itself a failure.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "verify_training_determinism.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_training_determinism", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check = _load()


def _manifest() -> dict[str, Any]:
    def split(n: int) -> dict[str, Any]:
        return {
            "n": n,
            "columns": {
                "shard": [0] * n,
                "row": list(range(n)),
                "person": [i % 2 for i in range(n)],
            },
        }

    return {
        "source": {"shards": ["kept"]},
        "splits": {
            "train_quality": split(10),
            "validation": split(6),
            "test": split(4),
        },
    }


def test_subset_takes_the_first_records_of_each_named_split() -> None:
    subset = check.subset_manifest(_manifest(), {"train_quality": 4, "validation": 2})
    train = subset["splits"]["train_quality"]
    assert train["n"] == 4
    assert train["columns"]["row"] == [0, 1, 2, 3]
    assert subset["splits"]["validation"]["columns"]["person"] == [0, 1]


def test_subset_leaves_the_rest_alone_and_does_not_mutate() -> None:
    original = _manifest()
    subset = check.subset_manifest(original, {"train_quality": 4})
    assert subset["source"] == original["source"]
    assert subset["splits"]["test"] == original["splits"]["test"]
    assert original["splits"]["train_quality"]["n"] == 10


def test_subset_larger_than_the_split_is_refused() -> None:
    with pytest.raises(ValueError, match="train_quality"):
        check.subset_manifest(_manifest(), {"train_quality": 11})


AGREE = {"run_a": "x", "run_b": "x", "killed_and_resumed": "x"}


def test_verdict_passes_when_every_run_agrees_and_the_control_differs() -> None:
    assert check.verdict(AGREE, control="y") == 0


def test_verdict_fails_when_one_run_differs() -> None:
    assert check.verdict({**AGREE, "run_b": "z"}, control="y") == 1


def test_verdict_fails_when_a_run_produced_nothing() -> None:
    assert check.verdict({**AGREE, "run_b": None}, control="y") == 1


def test_verdict_fails_when_the_seed_changes_nothing() -> None:
    """Identical digests from different seeds would mean the digest sees nothing."""
    assert check.verdict(AGREE, control="x") == 1


def test_only_a_failure_to_create_the_gpu_context_is_retried() -> None:
    """Dying before any computation cannot hide a divergence; anything else might."""
    oom = "InternalError: cudaSetDevice() on GPU:0 failed. Status: out of memory"
    assert check.never_started(1, oom)
    assert not check.never_started(
        1, "ResourceExhaustedError: OOM when allocating tensor"
    )
    assert not check.never_started(1, "ValueError: checkpoint is from another run")
    assert not check.never_started(0, oom)
    assert not check.never_started(check.KILLED, oom)


def test_verdict_fails_when_the_control_produced_nothing() -> None:
    assert check.verdict(AGREE, control=None) == 1


def test_synthetic_kd_cache_is_built_once_and_loads(tmp_path: Path) -> None:
    """A resumed worker must find the same cache bytes, or provenance refuses the resume."""
    from src import logit_cache
    from src.data import loader
    from tests.test_loader import TRAIN_0, _fixture
    from tests.test_loader import _manifest as fixture_manifest

    manifest = fixture_manifest(
        _fixture(tmp_path / "data", {TRAIN_0: ([0, 9, 18], [0, 1, 0])})
    )
    records = loader.split_records(manifest, "wv_train_quality")
    first = _load().synthetic_kd(tmp_path / "out", records)
    digest = logit_cache.sha256(first.cache)
    again = _load().synthetic_kd(tmp_path / "out", records)
    assert again == first and logit_cache.sha256(again.cache) == digest
    logits = logit_cache.load(first.cache, first.teacher, records)
    assert logits.shape == (3, 2) and len({tuple(r) for r in logits.tolist()}) == 3


def test_kd_is_a_head_suffix() -> None:
    assert _load().split_head("softmax+kd") == ("softmax", True)
    assert _load().split_head("softmax") == ("softmax", False)
