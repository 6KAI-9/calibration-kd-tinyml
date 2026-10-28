"""Build the split manifest from verified Hugging Face parquet shards (ROADMAP §6.0, §6.3).

Input is an explicit shard list (``path<TAB>size<TAB>sha256`` per line, committed in
``manifests/``) — the directory is never globbed. Every shard is size- and SHA-256-checked
before it is read. The manifest records, per split and per record: the shard it lives in,
its row within that shard, its filename, and every label / subgroup flag column. Image bytes
are not copied; the loader reads them from the shard at (shard, row).

Output is deterministic JSON (sorted keys, fixed separators), so the same shards always
produce the same bytes and the §6.3 SHA-256 is meaningful.

Usage:
    python scripts/build_manifest.py --splits validation test train_quality
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SHARDS = REPO / "manifests" / "hf_shards_v1.tsv"
DEFAULT_OUT = REPO / "manifests" / "splits_v1.json"
DEFAULT_DATA = Path.home() / "data" / "wake_vision_hf"
SOURCE_DATASET = "Harvard-Edge/Wake-Vision"
MANIFEST_VERSION = 1
BANNED = "train_large"  # §5: 15.2% label error
_SPLIT_RE = re.compile(
    r"^data/(validation|test|train_quality)(?:_part_\d+)?-\d+-of-\d+\.parquet$"
)


@dataclass(frozen=True)
class Shard:
    """One parquet shard as listed in the committed shard list."""

    path: str
    size: int
    sha256: str

    @property
    def split(self) -> str:
        """The Wake Vision split this shard belongs to, from its file name."""
        match = _SPLIT_RE.match(self.path)
        if match is None:
            raise ValueError(f"unrecognised shard path {self.path!r}")
        return match.group(1)


def load_shard_list(path: Path) -> list[Shard]:
    """Parse a ``path<TAB>size<TAB>sha256`` list. Refuses any ``train_large`` shard."""
    shards = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rel, size, sha = line.split("\t")
        if BANNED in rel:
            raise ValueError(f"{rel}: {BANNED} is banned (ROADMAP §5)")
        shards.append(Shard(rel, int(size), sha))
    return shards


def _verify(root: Path, shard: Shard) -> Path:
    """Return the shard's local path after checking its size and SHA-256."""
    local = root / shard.path
    if local.stat().st_size != shard.size:
        raise ValueError(
            f"{shard.path}: size {local.stat().st_size} != listed {shard.size}"
        )
    digest = hashlib.sha256()
    with local.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != shard.sha256:
        raise ValueError(f"{shard.path}: SHA-256 mismatch against the shard list")
    return local


def _read_metadata(local: Path) -> pl.DataFrame:
    """Every column except the image bytes."""
    columns = [c for c in pl.read_parquet_schema(local) if c != "image"]
    return pl.read_parquet(local, columns=columns)


def build_manifest(
    root: Path, shards: list[Shard], splits: list[str]
) -> dict[str, Any]:
    """Assemble the manifest for ``splits`` from the verified shards under ``root``."""
    wanted = sorted(set(splits))
    used = sorted((s for s in shards if s.split in wanted), key=lambda s: s.path)
    source: list[dict[str, Any]] = []
    frames: dict[str, list[pl.DataFrame]] = {split: [] for split in wanted}
    for index, shard in enumerate(used):
        meta = _read_metadata(_verify(root, shard))
        source.append(
            {"path": shard.path, "split": shard.split, "size": shard.size,
             "sha256": shard.sha256, "rows": meta.height}
        )  # fmt: skip
        frames[shard.split].append(
            meta.with_columns(
                pl.lit(index, dtype=pl.Int64).alias("shard"),
                pl.int_range(meta.height, dtype=pl.Int64).alias("row"),
            )
        )
    out: dict[str, Any] = {}
    for split in wanted:
        if not frames[split]:
            raise ValueError(f"no shards listed for split {split!r}")
        table = pl.concat(frames[split], how="vertical")
        out[split] = {
            "n": table.height,
            "columns": {name: table[name].to_list() for name in table.columns},
        }
    return {
        "version": MANIFEST_VERSION,
        "source": {"dataset": SOURCE_DATASET, "shards": source},
        "splits": out,
    }


def write_manifest(manifest: dict[str, Any], out: Path) -> None:
    """Write ``manifest`` as canonical JSON: sorted keys, no whitespace, trailing newline."""
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    out.write_bytes((text + "\n").encode("ascii"))


def main(argv: list[str] | None = None) -> int:
    """CLI: verify shards, build, write, and print the manifest's SHA-256."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--shards", type=Path, default=DEFAULT_SHARDS)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    manifest = build_manifest(args.data_dir, load_shard_list(args.shards), args.splits)
    write_manifest(manifest, args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    counts = {split: body["n"] for split, body in manifest["splits"].items()}
    print(f"wrote {args.out}  records={counts}  sha256={digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
