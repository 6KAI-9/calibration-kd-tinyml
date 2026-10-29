"""Verify the real input pipeline is byte-deterministic across processes (§13.2, task 1.3b).

P0's ``verify_determinism.py`` covers GPU kernel determinism only. This check runs the real
loader with the real augmentation at a fixed seed in fresh worker processes that differ in
TF thread-pool sizes (``tf.config.threading`` and the ``tf.data`` private threadpool) and
in ``PYTHONHASHSEED``. Each worker hashes the first ``BATCHES`` augmented training batches —
enough records to cross a shard boundary — and the parent requires every digest to match.

Exit code 0 if all workers agree, 1 otherwise.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEED = 42
BATCHES = 30
BATCH_SIZE = 64
RESOLUTION = 96
WORKER_ENVS: dict[str, dict[str, str]] = {
    "tf-default-threads": {"PYTHONHASHSEED": "0", "PIPELINE_THREADS": "0"},
    "single-thread": {"PYTHONHASHSEED": "12345", "PIPELINE_THREADS": "1"},
}


def verdict(digests: dict[str, str | None]) -> int:
    """0 if every worker produced the same digest, else 1 (printing the disagreement)."""
    values = set(digests.values())
    if None in values or len(values) != 1:
        for name, digest in digests.items():
            print(f"  {name}: {digest}")
        print(f"FAIL: input pipeline differs across {len(digests)} workers")
        return 1
    print(
        f"OK: {BATCHES} augmented batches of {BATCH_SIZE} byte-identical across "
        f"{len(digests)} processes ({', '.join(digests)}) at seed {SEED}"
    )
    return 0


def worker() -> None:
    """Hash the first ``BATCHES`` augmented training batches and print the digest."""
    sys.path.insert(0, str(REPO))
    import tensorflow as tf

    threads = int(os.environ.get("PIPELINE_THREADS", "0"))
    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(threads)
    from src.data import loader
    from src.data.augment import AugmentConfig

    dataset = loader.load_split(
        loader.TRAIN_SPLIT, RESOLUTION, BATCH_SIZE, shuffle_seed=SEED,
        augment_config=AugmentConfig.from_schema(), augment_seed=SEED,
    )  # fmt: skip
    if threads:
        options = tf.data.Options()
        options.threading.private_threadpool_size = threads
        dataset = dataset.with_options(options)
    digest = hashlib.sha256()
    for images, labels in dataset.take(BATCHES):
        digest.update(images.numpy().tobytes())
        digest.update(labels.numpy().tobytes())
    print(f"DIGEST {digest.hexdigest()}")


def _run_worker(env: dict[str, str]) -> str | None:
    result = subprocess.run(
        [sys.executable, __file__, "--worker"],
        check=False, capture_output=True, text=True, cwd=REPO,
        env={**os.environ, **env}, timeout=1_800,
    )  # fmt: skip
    for line in result.stdout.splitlines():
        if line.startswith("DIGEST "):
            return line.split()[1]
    print(result.stderr[-2_000:], file=sys.stderr)
    return None


def main(argv: list[str] | None = None) -> int:
    """Run every worker configuration and compare their digests."""
    args = sys.argv[1:] if argv is None else argv
    if args == ["--worker"]:
        worker()
        return 0
    return verdict({name: _run_worker(env) for name, env in WORKER_ENVS.items()})


if __name__ == "__main__":
    sys.exit(main())
