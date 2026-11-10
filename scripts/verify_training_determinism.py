"""Two-process byte-identical check for one training configuration (ROADMAP §13.6).

Runs ``src.train.run_training`` for 2 epochs on a subset of the real shards in fresh processes and
compares a digest of the final weights, optimizer state and per-epoch log. Every run must agree:
two unbroken runs and one hard-killed mid-stage then resumed. A different seed must disagree, or
the digest is not seeing anything. With ``--load`` it also compiles and trains while a concurrent
GPU job loads the device, because a timing-based choice would pass on an idle GPU and diverge there.

``enable_op_determinism`` used to raise on an op with no deterministic GPU kernel. The flags in
``src/determinism.py`` do not do that everywhere, so this check is that guard: every new training
configuration passes it before its first real run, as part of its task's acceptance test.

Exit code 0 if all runs agree and the control differs, 1 otherwise.

Usage (inside WSL, from the repo root, after ``source scripts/env.sh``, no fetch running):
    python scripts/verify_training_determinism.py [--head softmax] [--kd] [--load]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SEED = 1
CONTROL_SEED = 2
SIZES = {"train_quality": 8000, "validation": 1024}
EPOCHS = 2
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
KILL_AT = 1  # before epoch 1, mid-stage, so the optimizer state must be restored
KILLED = 42
NEVER = -1
TIMEOUT_SECONDS = 1_800
START_ATTEMPTS = 5
START_RETRY_SECONDS = 10
SPLITS = ("wv_train_quality", "wv_validation")
LOAD_RESOLUTION = 224
LOAD_BATCH = 16
LOAD_MEMORY_MB = 3_000  # leaves the checked run room to create its GPU context
GROWTH = {
    "TF_FORCE_GPU_ALLOW_GROWTH": "true"
}  # two processes must share the GPU's memory


def subset_manifest(manifest: dict[str, Any], sizes: dict[str, int]) -> dict[str, Any]:
    """``manifest`` with the named splits cut to their first ``sizes`` records, in a new dict."""
    splits = dict(manifest["splits"])
    for name, size in sizes.items():
        split = splits[name]
        if size > split["n"]:
            raise ValueError(f"{name} has {split['n']} records, asked for {size}")
        columns = {key: values[:size] for key, values in split["columns"].items()}
        splits[name] = {**split, "n": size, "columns": columns}
    return {**manifest, "splits": splits}


def verdict(digests: dict[str, str | None], control: str | None) -> int:
    """0 if every run produced one digest and the other seed produced another, else 1."""
    values = set(digests.values())
    for name, digest in {**digests, "control_other_seed": control}.items():
        print(f"  {name}: {digest}")
    if None in values or len(values) != 1:
        print(f"FAIL: training differs across {len(digests)} runs")
        return 1
    if control is None or control in values:
        print("FAIL: another seed gave the same digest, so the digest proves nothing")
        return 1
    print(f"OK: {len(digests)} runs byte-identical; another seed differs")
    return 0


def never_started(returncode: int, stderr: str) -> bool:
    """True if a run died creating its GPU context, before computing anything.

    Beside another GPU process this fails intermittently under WSL. It is the only failure
    retried: a run that computed nothing cannot hide a divergence, but one that did might.
    """
    if returncode in (0, KILLED):
        return False
    return "cudaSetDevice" in stderr and "out of memory" in stderr


def split_head(head: str) -> tuple[str, bool]:
    """``softmax+kd`` names the KD configuration of the softmax head."""
    base, _, suffix = head.partition("+")
    return base, suffix == "kd"


def synthetic_kd(out: Path, records: Any) -> Any:
    """A seeded toy teacher's real logit cache for ``records``, built once per output directory.

    Built on CPU from fixed inputs, so its logits are the same in every process; reused if present,
    because a resumed run must see the same cache bytes its provenance recorded.
    """
    import keras
    import numpy as np
    import tensorflow as tf

    from src import logit_cache, train

    kd_dir = out / "kd"
    teacher = kd_dir / "teacher_synthetic_s1_fp32.keras"
    cache = kd_dir / "logits" / f"{teacher.stem}.npz"
    setup = train.KDSetup(teacher=teacher, cache=cache, temperature=4.0, lambda_kd=0.5)
    if cache.is_file():
        return setup
    n = records.labels.size
    with tf.device("/CPU:0"):
        keras.utils.set_random_seed(7)
        x = keras.Input((8,))
        model = keras.Model(
            x, keras.layers.Softmax()(keras.layers.Dense(2, name="logits")(x))
        )
        kd_dir.mkdir(parents=True, exist_ok=True)
        model.save(teacher)
        inputs = np.random.default_rng(7).normal(size=(n, 8)).astype(np.float32)
        ds = tf.data.Dataset.from_tensor_slices((inputs, records.labels)).batch(256)
        logit_cache.build(model, ds, records, teacher, cache.parent)
    return setup


def worker(out: Path, seed: int, kill_at: int, head: str) -> None:
    """Train, dying hard before epoch ``kill_at``; print the digest of the finished run."""
    sys.path.insert(0, str(REPO))
    import keras

    from src import train
    from src.data import loader

    seeds = train.epoch_seeds

    def die_at(run_seed: int, epoch: int) -> tuple[int, int]:
        if epoch == kill_at:
            os._exit(KILLED)
        return seeds(run_seed, epoch)

    train.epoch_seeds = die_at
    manifest = subset_manifest(loader.read_manifest(), SIZES)
    config = train.TrainConfig(
        "adam", BATCH_SIZE, (train.Stage(EPOCHS, LEARNING_RATE),)
    )
    head, use_kd = split_head(head)
    kd = (
        synthetic_kd(out, loader.split_records(manifest, SPLITS[0])) if use_kd else None
    )
    cell = "c1" if use_kd else "baseline"
    history = train.run_training(
        config, manifest, loader.DATA_DIR, out, seed=seed, cell=cell, head=head,
        splits=SPLITS, kd=kd,
    )  # fmt: skip
    model = keras.saving.load_model(out / f"{cell}_s{seed}_fp32.keras")
    digest = hashlib.sha256()
    for array in model.get_weights():
        digest.update(array.tobytes())
    for variable in model.optimizer.variables:
        digest.update(variable.numpy().tobytes())
    digest.update(json.dumps(history["epochs"], sort_keys=True).encode("ascii"))
    print(f"DIGEST {digest.hexdigest()}")


def load_worker() -> None:
    """Keep the GPU busy with ResNet-50 train steps; print READY once it is really running."""
    import keras
    import numpy as np
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.set_logical_device_configuration(
            gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=LOAD_MEMORY_MB)]
        )
    shape = (LOAD_BATCH, LOAD_RESOLUTION, LOAD_RESOLUTION, 3)
    images = np.random.default_rng(0).uniform(-1, 1, shape).astype(np.float32)
    labels = np.zeros(LOAD_BATCH, np.int32)
    model = keras.applications.ResNet50(weights=None, classes=2, input_shape=shape[1:])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    batches = tf.data.Dataset.from_tensors((images, labels)).repeat()
    model.fit(batches, steps_per_epoch=5, epochs=1, verbose=0)
    print("READY", flush=True)
    model.fit(batches, steps_per_epoch=1_000_000, epochs=1, verbose=0)


def _run(
    out: Path, seed: int, kill_at: int, head: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable, __file__, "--worker", str(out), str(seed), str(kill_at), head,
    ]  # fmt: skip
    for attempt in range(1, START_ATTEMPTS + 1):
        result = subprocess.run(
            command, check=False, capture_output=True, text=True, cwd=REPO,
            env={**os.environ, **(env or {})}, timeout=TIMEOUT_SECONDS,
        )  # fmt: skip
        if not never_started(result.returncode, result.stderr):
            break
        print(f"  GPU context failed to start, attempt {attempt}", flush=True)
        time.sleep(START_RETRY_SECONDS)
    return result


def _digest(result: subprocess.CompletedProcess[str]) -> str | None:
    for line in result.stdout.splitlines():
        if line.startswith("DIGEST "):
            return line.split()[1]
    print(result.stderr[-2_000:], file=sys.stderr)
    return None


def _train(out: Path, head: str, env: dict[str, str] | None = None) -> str | None:
    return _digest(_run(out, SEED, NEVER, head, env))


def _kill(out: Path, head: str, env: dict[str, str] | None = None) -> bool:
    killed = _run(out, SEED, KILL_AT, head, env)
    if killed.returncode != KILLED:
        print(
            f"expected a kill, got exit {killed.returncode}: {killed.stderr[-2_000:]}"
        )
    return killed.returncode == KILLED


def _gpu_utilization() -> str:
    sample = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
        check=False, capture_output=True, text=True,
    )  # fmt: skip
    return sample.stdout.strip() or "unavailable"


def _under_load(root: Path, head: str) -> dict[str, str | None]:
    """Compile and train beside a real GPU job, unbroken and through a kill and resume."""
    job = subprocess.Popen(
        [sys.executable, __file__, "--load-worker"], stdout=subprocess.PIPE, text=True,
        cwd=REPO,
    )  # fmt: skip
    try:
        assert job.stdout is not None
        if job.stdout.readline().strip() != "READY":
            raise RuntimeError("the GPU load job did not start")
        print(f"  GPU under load: {_gpu_utilization()}", flush=True)
        digests = {"under_load": _train(root / "under_load", head, GROWTH)}
        killed = _kill(root / "resumed_under_load", head, GROWTH)
        digests["killed_and_resumed_under_load"] = (
            _train(root / "resumed_under_load", head, GROWTH) if killed else None
        )
        print(f"  GPU under load: {_gpu_utilization()}", flush=True)
        if job.poll() is not None:
            raise RuntimeError("the GPU load job died during the check")
        return digests
    finally:
        job.terminate()
        job.wait()


def main(argv: list[str] | None = None) -> int:
    """Run every scenario for one configuration and compare their digests."""
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["--worker"]:
        worker(Path(args[1]), int(args[2]), int(args[3]), args[4])
        return 0
    if args[:1] == ["--load-worker"]:
        load_worker()
        return 0
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--head", default="softmax")
    parser.add_argument("--load", action="store_true")
    parser.add_argument(
        "--kd", action="store_true", help="the KD configuration (task 2.7)"
    )
    options = parser.parse_args(args)
    if options.kd:
        options.head = f"{options.head}+kd"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        digests: dict[str, str | None] = {
            "run_a": _train(root / "a", options.head),
            "run_b": _train(root / "b", options.head),
        }
        killed = _kill(root / "killed", options.head)
        digests["killed_and_resumed"] = (
            _train(root / "killed", options.head) if killed else None
        )
        if options.load:
            digests.update(_under_load(root, options.head))
        control = _digest(_run(root / "control", CONTROL_SEED, NEVER, options.head))
    return verdict(digests, control)


if __name__ == "__main__":
    sys.exit(main())
