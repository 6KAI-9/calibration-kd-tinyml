"""Acceptance tests for ROADMAP §8.2: the config schema exists complete at P0."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

SCHEMA = Path(__file__).resolve().parents[1] / "configs" / "experiment_schema.yaml"

# Transcribed from ROADMAP §8.2 — the spec, not program output.
REQUIRED_KEYS: dict[str, set[str]] = {
    "run": {"cell", "seed", "manifest_sha256"},
    "data": {
        "train_split",
        "val_split",
        "anchor_eval",
        "primary_eval",
        "subsample",
        "sealed_splits",
        "student_res",
        "teacher_res",
        "normalization",
        "horizontal_flip",
        "crop_axis_fraction",
    },
    "model": {"student", "head", "evidence_activation"},
    "train": {"optimizer", "batch_size", "stages"},
    "teacher": {
        "checkpoint",
        "objective",
        "focal_gamma",
        "label_smoothing",
        "seeds",
        "train",
    },
    "kd": {"enabled", "target", "temperature", "lambda_kd"},
    "edl": {"beta_max", "kl_warmup_epochs", "kl_ramp_epochs"},
    "quant": {"variants", "rep_dataset", "rep_samples", "rep_seed"},
}

SEALED = [
    "wv_test",
    "wv_test_lighting",
    "wv_test_distance",
    "wv_test_depiction",
    "wv_test_gender",
    "wv_test_age",
]


@pytest.fixture(scope="module")
def schema() -> dict[str, Any]:
    with SCHEMA.open(encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    assert isinstance(loaded, dict)
    return loaded


def test_every_section_and_key_present(schema: dict[str, Any]) -> None:
    assert set(schema) == set(REQUIRED_KEYS)
    for section, keys in REQUIRED_KEYS.items():
        assert set(schema[section]) == keys, section


def test_locked_scope_values(schema: dict[str, Any]) -> None:
    """§5 locked decisions; changing any of these needs an ADR, not a config edit."""
    assert schema["data"]["train_split"] == "wv_train_quality"
    assert schema["data"]["student_res"] == 96
    assert schema["data"]["teacher_res"] == 224
    assert schema["data"]["normalization"] == "[-1,1]"
    assert schema["model"]["student"] == "mobilenet_v1_025"
    assert schema["model"]["evidence_activation"] == "relu"
    assert schema["kd"]["target"] == "expected_probability"
    assert schema["quant"]["variants"] == ["full_int8", "boundary_int8"]


def test_banned_values_absent(schema: dict[str, Any]) -> None:
    text = SCHEMA.read_text(encoding="utf-8")
    assert "train_large" not in text
    assert "feature_level" not in yaml.safe_dump(schema)


def test_all_sealed_splits_listed(schema: dict[str, Any]) -> None:
    assert schema["data"]["sealed_splits"] == SEALED


def test_split_names_share_the_wv_prefix(schema: dict[str, Any]) -> None:
    """One prefix everywhere, so config names and sealed names cannot drift apart."""
    assert schema["data"]["train_split"] == "wv_train_quality"
    assert schema["data"]["val_split"] == "wv_validation"
    assert schema["data"]["primary_eval"] == "wv_test"


def test_configured_primary_eval_is_sealed(schema: dict[str, Any]) -> None:
    """The split the config evaluates on must be one the sealing guard actually seals."""
    from src.data.sealing import is_sealed

    assert is_sealed(schema["data"]["primary_eval"])
    assert not is_sealed(schema["data"]["train_split"])
    assert not is_sealed(schema["data"]["val_split"])


def test_subsample_left_open(schema: dict[str, Any]) -> None:
    """§5.2 is a human decision; the schema must not pre-empt it."""
    assert schema["data"]["subsample"] is None
