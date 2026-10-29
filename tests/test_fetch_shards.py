"""scripts/fetch_shards.sh, run for real against local file:// shards (no network).

Checks: verified download, byte-identical copies, cached re-run, a bad checksum is a FAIL,
and train_quality is never started unless validation + test verified clean. Drop hardening:
an unreachable shard keeps its partial, does not stop the run, is re-attempted on later
passes without re-hashing finished shards, and every shard outcome is timestamped.
"""

from __future__ import annotations

import hashlib
import os
import re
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


FAST_FAIL = {"FETCH_RETRIES": "0", "FETCH_RETRY_DELAY": "0"}


def _run(
    src: Path, shard_list: Path, dest: Path, **extra_env: str
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "HF_BASE": f"file://{src}",
        "SHARD_LIST": str(shard_list),
        "FETCH_ROUNDS": "1",
        **extra_env,
    }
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


def test_every_completed_shard_is_logged_with_a_timestamp(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    src, shard_list = source
    result = _run(src, shard_list, tmp_path / "dest")
    assert result.returncode == 0, result.stdout + result.stderr
    stamped = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \S+ OK data/", re.MULTILINE)
    assert len(stamped.findall(result.stdout)) == 3


def test_unreachable_shard_keeps_partial_and_run_continues(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    """A shard that exhausts its retries is reported, not fatal; its partial survives."""
    src, shard_list = source
    dest = tmp_path / "dest"
    partial = dest / SHARDS[0]
    partial.parent.mkdir(parents=True)
    partial.write_bytes((src / SHARDS[0]).read_bytes()[:1000])
    (src / SHARDS[0]).unlink()  # the "network" can no longer serve it
    result = _run(src, shard_list, dest, FETCH_PASSES="1", **FAST_FAIL)
    assert result.returncode != 0
    assert partial.stat().st_size == 1000  # kept for the next resume, not deleted
    assert (dest / SHARDS[1]).read_bytes() == (src / SHARDS[1]).read_bytes()
    summary = result.stdout.split("did not verify after")[-1]
    assert f"FAIL {SHARDS[0]}" in summary
    assert "train_quality NOT started" in result.stdout


def test_failed_shard_is_reattempted_on_later_passes_only(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    """Later passes revisit only the failures: finished shards are not re-hashed."""
    src, shard_list = source
    (src / SHARDS[0]).unlink()
    dest = tmp_path / "dest"
    result = _run(src, shard_list, dest, FETCH_PASSES="3", **FAST_FAIL)
    assert result.returncode != 0
    assert result.stdout.count(f"INCOMPLETE {SHARDS[0]}") == 3
    assert "pass 2/3" in result.stdout and "pass 3/3" in result.stdout
    assert result.stdout.count(f"OK {SHARDS[1]}") == 1
    assert "OK (cached)" not in result.stdout


def test_oversized_file_is_deleted_before_resume_and_refetched(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    """Bigger than expected (a full body appended to a partial) is never a valid partial."""
    src, shard_list = source
    dest = tmp_path / "dest"
    big = dest / SHARDS[0]
    big.parent.mkdir(parents=True)
    big.write_bytes((src / SHARDS[0]).read_bytes() * 2)
    result = _run(src, shard_list, dest, FETCH_PASSES="1", **FAST_FAIL)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"BAD {SHARDS[0]} (oversized" in result.stdout
    assert big.read_bytes() == (src / SHARDS[0]).read_bytes()


def test_outer_loop_reruns_until_every_shard_verifies(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    """A round that ends with failures is re-run after a delay; recovery ends the loop."""
    src, shard_list = source
    stash = (src / SHARDS[0]).read_bytes()
    (src / SHARDS[0]).unlink()
    dest = tmp_path / "dest"
    env = {
        **os.environ,
        "HF_BASE": f"file://{src}",
        "SHARD_LIST": str(shard_list),
        "FETCH_PASSES": "1",
        "FETCH_ROUNDS": "3",
        "FETCH_ROUND_DELAY": "1",
        **FAST_FAIL,
    }
    proc = subprocess.Popen(
        ["bash", str(SCRIPT), str(dest)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    lines = []
    for line in proc.stdout:
        lines.append(line)
        if "next round in" in line:  # the "network" comes back during the wait
            (src / SHARDS[0]).write_bytes(stash)
    out = "".join(lines)
    assert proc.wait(timeout=60) == 0, out
    assert "round 2/3" in out and "round 3/3" not in out
    assert (dest / SHARDS[0]).read_bytes() == stash
    assert (dest / SHARDS[2]).exists()


def test_shard_is_given_up_after_three_bad_verdicts(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    """A permanently bad checksum stops being re-downloaded, and no round re-runs for it."""
    src, shard_list = source
    text = shard_list.read_text(encoding="utf-8").splitlines()
    rel, size, _ = text[2].split("\t")
    text[2] = f"{rel}\t{size}\t{'0' * 64}"
    shard_list.write_text("\n".join(text) + "\n", encoding="utf-8")
    result = _run(
        src,
        shard_list,
        tmp_path / "dest",
        FETCH_PASSES="5",
        FETCH_ROUNDS="3",
        FETCH_ROUND_DELAY="0",
        **FAST_FAIL,
    )
    assert result.returncode != 0
    assert result.stdout.count(f"BAD {SHARDS[2]}") == 3
    assert f"GAVE UP {SHARDS[2]}" in result.stdout
    assert f"FAIL {SHARDS[2]} (gave up" in result.stdout
    assert "round 2/3" not in result.stdout


def test_outer_loop_gives_up_after_its_round_cap(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    src, shard_list = source
    (src / SHARDS[0]).unlink()
    result = _run(
        src,
        shard_list,
        tmp_path / "dest",
        FETCH_PASSES="1",
        FETCH_ROUNDS="2",
        FETCH_ROUND_DELAY="0",
        **FAST_FAIL,
    )
    assert result.returncode != 0
    assert result.stdout.count(f"INCOMPLETE {SHARDS[0]}") == 2
    assert "round 2/2" in result.stdout
