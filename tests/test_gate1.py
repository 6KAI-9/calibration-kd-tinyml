"""Gate 1 (ROADMAP §15): floor, INT8 drop and size, decided from results files only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src import gate1
from src.results import RunResult, parse_result, result_to_dict
from tests.results_factory import make_result


def _fp32(accuracy: float, **kw: Any) -> RunResult:
    return parse_result(
        make_result(cell="baseline", split="vww_test", accuracy=accuracy, **kw)
    )


def _int8(accuracy: float, size_kb: float | None, **kw: Any) -> RunResult:
    raw = make_result(
        cell="baseline", precision="int8", rep="cleanrep", split="vww_test",
        accuracy=accuracy, **kw,
    )  # fmt: skip
    raw["metrics"]["size_kb"] = size_kb
    return parse_result(raw)


def _pair(
    fp32: float = 0.85, int8: float = 0.845, size_kb: float | None = 300.0
) -> tuple[RunResult, RunResult]:
    return _fp32(fp32), _int8(int8, size_kb)


def _failed(fp32: RunResult, int8: RunResult) -> set[str]:
    return {c.name for c in gate1.check_gate1(fp32, int8) if not c.passed}


def test_all_checks_pass_on_a_healthy_pair() -> None:
    assert _failed(*_pair()) == set()


def test_floor_is_inclusive_at_eighty_percent() -> None:
    assert "floor" not in _failed(*_pair(fp32=0.80, int8=0.80))
    assert "floor" in _failed(*_pair(fp32=0.7999, int8=0.7999))


def test_int8_drop_must_stay_strictly_under_the_limit() -> None:
    assert "int8_drop" not in _failed(*_pair(fp32=0.85, int8=0.8355))
    assert "int8_drop" in _failed(*_pair(fp32=0.85, int8=0.8345))


def test_an_int8_gain_is_not_a_drop() -> None:
    assert "int8_drop" not in _failed(*_pair(fp32=0.85, int8=0.90))


def test_size_limit_is_inclusive() -> None:
    assert "size" not in _failed(*_pair(size_kb=325.0))
    assert "size" in _failed(*_pair(size_kb=325.1))


def test_an_unmeasured_size_fails() -> None:
    assert "size" in _failed(*_pair(size_kb=None))


def test_results_on_the_wrong_split_are_refused() -> None:
    wrong = parse_result(make_result(cell="baseline", split="wv_validation"))
    with pytest.raises(ValueError, match="vww_test"):
        gate1.check_gate1(wrong, _int8(0.84, 300.0))


def test_precisions_must_be_fp32_then_int8() -> None:
    fp32, int8 = _pair()
    with pytest.raises(ValueError, match="fp32"):
        gate1.check_gate1(int8, fp32)


def test_pair_must_share_seed_and_sample_count() -> None:
    with pytest.raises(ValueError, match="seed"):
        gate1.check_gate1(_fp32(0.85, seed=1), _int8(0.84, 300.0, seed=2))
    with pytest.raises(ValueError, match="n "):
        gate1.check_gate1(_fp32(0.85, n=1000), _int8(0.84, 300.0, n=999))


def _save(result_dir: Path, name: str, raw: dict[str, Any]) -> None:
    (result_dir / name).write_text(json.dumps(raw), "utf-8")


def _write(result_dir: Path, fp32: float, int8: float) -> None:
    a, b = _pair(fp32=fp32, int8=int8)
    _save(result_dir, "baseline_s1_fp32_vww_test.json", result_to_dict(a))
    _save(result_dir, "baseline_s1_int8_cleanrep_vww_test.json", result_to_dict(b))


def _write_validation(result_dir: Path, fp32: float, int8: float, **kw: Any) -> None:
    common = {"cell": "baseline", "split": "wv_validation", "n": 18_582, **kw}
    _save(
        result_dir,
        "baseline_s1_fp32_wv_validation.json",
        make_result(accuracy=fp32, **common),
    )
    _save(
        result_dir,
        "baseline_s1_int8_cleanrep_wv_validation.json",
        make_result(accuracy=int8, precision="int8", rep="cleanrep", **common),
    )


def test_cli_exit_code_follows_the_checks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_validation(tmp_path, 0.84, 0.835)
    _write(tmp_path, 0.85, 0.845)
    assert gate1.main(["--results", str(tmp_path)]) == 0
    assert "PASS floor" in capsys.readouterr().out
    _write(tmp_path, 0.70, 0.69)
    assert gate1.main(["--results", str(tmp_path)]) == 1
    assert "FAIL floor" in capsys.readouterr().out


def test_validation_accuracy_is_shown_beside_a_failed_floor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It separates a domain gap (validation healthy) from a pipeline bug (both low)."""
    _write_validation(tmp_path, 0.8765, 0.8701)
    _write(tmp_path, 0.70, 0.69)
    gate1.main(["--results", str(tmp_path)])
    out = capsys.readouterr().out
    assert "RECORDED wv_validation" in out
    assert "0.8765" in out and "0.8701" in out


def test_a_low_validation_accuracy_does_not_fail_the_gate(tmp_path: Path) -> None:
    """Recorded, not gated."""
    _write_validation(tmp_path, 0.10, 0.10)
    _write(tmp_path, 0.85, 0.845)
    assert gate1.main(["--results", str(tmp_path)]) == 0


def test_the_gate_fails_until_validation_has_been_recorded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path, 0.85, 0.845)
    assert gate1.main(["--results", str(tmp_path)]) == 1
    assert "FAIL wv_validation_recorded" in capsys.readouterr().out


def test_a_validation_record_from_another_seed_is_refused(tmp_path: Path) -> None:
    _write_validation(tmp_path, 0.84, 0.835, seed=2)
    _write(tmp_path, 0.85, 0.845)
    with pytest.raises(ValueError, match="seed"):
        gate1.main(["--results", str(tmp_path)])
