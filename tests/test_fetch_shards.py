"""scripts/fetch_shards.sh, run for real against local file:// shards (no network).

Checks: verified download, byte-identical copies, cached re-run, a bad checksum is a FAIL,
and train_quality is never started unless validation + test verified clean.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_shards.sh"
SHARDS = [
    "data/validation-00000-of-00001.parquet",
    "data/test-00000-of-00001.parquet",
    "data/train_quality_part_0-00000-of-00001.parquet",
]


@pytest.fixture()
def source(tmp_path: Path) -> tuple[Path, Path]:
    """A fake Hugging Face tree plus a shard list with real sizes and SHA-256s."""
    src = tmp_path / "hf"
    lines = []
    for i, rel in enumerate(SHARDS):
        path = src / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(os.urandom(4096 + i))
        lines.append(
            f"{rel}\t{path.stat().st_size}\t{hashlib.sha256(path.read_bytes()).hexdigest()}"
        )
    shard_list = tmp_path / "shards.tsv"
    shard_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return src, shard_list


def _run(src: Path, shard_list: Path, dest: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "HF_BASE": f"file://{src}", "SHARD_LIST": str(shard_list)}
    return subprocess.run(
        ["bash", str(SCRIPT), str(dest)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def test_downloads_and_verifies_every_shard(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    src, shard_list = source
    dest = tmp_path / "dest"
    result = _run(src, shard_list, dest)
    assert result.returncode == 0, result.stdout + result.stderr
    for rel in SHARDS:
        assert (dest / rel).read_bytes() == (src / rel).read_bytes()
    assert result.stdout.count("OK data/") == 3


def test_rerun_uses_verified_cache(source: tuple[Path, Path], tmp_path: Path) -> None:
    src, shard_list = source
    dest = tmp_path / "dest"
    _run(src, shard_list, dest)
    result = _run(src, shard_list, dest)
    assert result.returncode == 0
    assert result.stdout.count("OK (cached) data/") == 3


def test_resumes_a_truncated_partial(source: tuple[Path, Path], tmp_path: Path) -> None:
    src, shard_list = source
    dest = tmp_path / "dest"
    partial = dest / SHARDS[1]
    partial.parent.mkdir(parents=True)
    partial.write_bytes((src / SHARDS[1]).read_bytes()[:1000])
    result = _run(src, shard_list, dest)
    assert result.returncode == 0, result.stdout + result.stderr
    assert partial.read_bytes() == (src / SHARDS[1]).read_bytes()


def test_bad_checksum_fails_and_blocks_train_quality(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    src, shard_list = source
    text = shard_list.read_text(encoding="utf-8").splitlines()
    rel, size, _ = text[1].split("\t")
    text[1] = f"{rel}\t{size}\t{'0' * 64}"
    shard_list.write_text("\n".join(text) + "\n", encoding="utf-8")
    dest = tmp_path / "dest"
    result = _run(src, shard_list, dest)
    assert result.returncode != 0
    assert f"FAIL {SHARDS[1]}" in result.stdout
    assert not (dest / SHARDS[1]).exists()
    assert not (dest / SHARDS[2]).exists()
    assert "train_quality NOT started" in result.stdout
