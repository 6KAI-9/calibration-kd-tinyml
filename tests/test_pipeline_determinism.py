"""Task 1.3b: end-to-end input-pipeline determinism against the real loader (§13.2, §14 P1).

P0's `verify_determinism.py` covers GPU kernels only. Here the real loader + augmentation
must produce byte-identical batches at a fixed seed in two fresh processes that differ in
TF thread-pool sizes and Python hash seed — the dominant nondeterminism sources are
`tf.data` threading and any hidden global state, and a single process cannot expose those.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from functools import cache
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "verify_pipeline_determinism.py"


@cache
def _vp() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_pipeline_script", SCRIPT)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_identical_digests_pass() -> None:
    assert _vp().verdict({"a": "f" * 64, "b": "f" * 64}) == 0


def test_differing_digests_fail() -> None:
    assert _vp().verdict({"a": "f" * 64, "b": "e" * 64}) == 1


def test_a_worker_without_a_digest_fails() -> None:
    assert _vp().verdict({"a": "f" * 64, "b": None}) == 1


def test_workers_differ_in_threading_and_hash_seed() -> None:
    envs = _vp().WORKER_ENVS
    assert len(envs) >= 2
    assert len({tuple(sorted(e.items())) for e in envs.values()}) == len(envs)


def test_the_check_spans_more_than_one_shard() -> None:
    """The batches hashed must cross a shard boundary, or shard switching goes unchecked."""
    manifest = json.loads((REPO / "manifests" / "splits_v1.json").read_bytes())
    largest = max(
        s["rows"] for s in manifest["source"]["shards"] if s["split"] == "train_quality"
    )
    assert _vp().BATCHES * _vp().BATCH_SIZE > largest


def test_real_pipeline_is_byte_identical_across_processes() -> None:
    assert _vp().main([]) == 0
