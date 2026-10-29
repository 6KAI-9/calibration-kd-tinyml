"""ROADMAP §13.1 row 2 / task 0.8: the manifest's SHA-256 matches the hash locked in config.

The hash is computed here from the file's bytes, never copied from a program's output.
Once locked, `manifests/splits_v1.json` must not change (CLAUDE.md forbidden actions).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "manifests" / "splits_v1.json"
SCHEMA = REPO / "configs" / "experiment_schema.yaml"


def _locked() -> str:
    config = yaml.safe_load(SCHEMA.read_text(encoding="utf-8"))
    return str(config["run"]["manifest_sha256"])


def test_locked_hash_is_a_sha256_hex_digest() -> None:
    assert re.fullmatch(r"[0-9a-f]{64}", _locked())


def test_manifest_hash() -> None:
    assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == _locked()
