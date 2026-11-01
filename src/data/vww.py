"""The VWW test set: labels from its manifest, image bytes from ``val2014.zip`` (task 1.9).

The manifest is built by ``scripts/build_vww_manifest.py`` (task 1.8b). A missing image raises
rather than shrinking the test set: Gate 1's N is the manifest's N. No TensorFlow here;
decoding goes through the same ``loader.preprocess`` every other split uses.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
VWW_MANIFEST = REPO / "manifests" / "vww_minival_v1.json"
VAL2014_ZIP = Path.home() / "data" / "coco2014" / "val2014.zip"
ZIP_PREFIX = "val2014/"


@dataclass(frozen=True)
class VwwTestSet:
    """Image names and labels in manifest order, with the hash of the manifest file."""

    file_names: list[str]
    labels: np.ndarray
    manifest_sha256: str


def read_vww_manifest(path: Path = VWW_MANIFEST) -> VwwTestSet:
    """Load and validate the VWW test manifest."""
    raw = path.read_bytes()
    data = json.loads(raw)
    names = data["records"]["file_name"]
    labels = data["records"]["label"]
    n = data["n"]
    if len(names) != n or len(labels) != n:
        raise ValueError(
            f"{path}: n={n} but {len(names)} file names and {len(labels)} labels"
        )
    if not set(labels) <= {0, 1}:
        raise ValueError(f"{path}: a label outside {{0, 1}}: {sorted(set(labels))}")
    return VwwTestSet(
        file_names=list(names),
        labels=np.asarray(labels, dtype=np.int64),
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
    )


def iter_image_bytes(archive: Path, file_names: Sequence[str]) -> Iterator[bytes]:
    """Encoded bytes of each named image, in the order given."""
    with zipfile.ZipFile(archive) as z:
        for name in file_names:
            yield z.read(ZIP_PREFIX + name)
