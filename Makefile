# calibration-kd-tinyml — gate and workflow commands (ROADMAP §0, §13.5, §14, §15).
# Run inside WSL from the repo root. Every recipe sources scripts/env.sh first: it selects the
# venv on ext4 and carries the TF 2.21 cuSOLVER workaround (docs/DECISIONS.md).
# Never run a TensorFlow target while the dataset fetch is running (DECISIONS.md, WSL cap).

SHELL := /bin/bash
.SHELLFLAGS := -eo pipefail -c
ENV := source scripts/env.sh &&

.PHONY: setup manifest audit-subgroups determinism p0 p1-gate ci metrics check-numbers train-baseline train-teacher eval-teacher train-teacher-b eval-teacher-b

BASELINE_LOG := artifacts/baseline_s1_fp32.log
TEACHER_LOG := artifacts/teacher_a_s1_fp32.log
TEACHER_B_LOG := artifacts/teacher_b_s1_fp32.log
TEACHER_ENV := CKD_TEACHER_NO_DETERMINISM=1

## Install the locked environment.
setup:
	$(ENV) uv sync --locked

## Rebuild manifests/splits_v1.json from the committed shard list (§6.3).
manifest:
	$(ENV) python scripts/build_manifest.py --splits validation test train_quality

## Print the §21 subgroup table for validation and test from the manifest.
audit-subgroups:
	$(ENV) python scripts/audit_subgroups.py --split validation
	$(ENV) python scripts/audit_subgroups.py --split test

## Fixed seed => bit-identical weights (§0.4), byte-identical augmented batches across
## processes through the real loader (§13.2, task 1.3b), and byte-identical training across
## processes, including a hard kill and resume, on real shards (§13.6).
determinism:
	$(ENV) python scripts/verify_determinism.py
	$(ENV) python scripts/verify_pipeline_determinism.py
	$(ENV) python scripts/verify_training_determinism.py
	$(ENV) python scripts/verify_training_determinism.py --kd

## Gate 0. §14's command (manifest, sealing, op support) plus the rest of §15's Gate 0
## table: subgroup audit, split arithmetic, determinism.
p0:
	$(ENV) python -m pytest -q tests/test_manifest* tests/test_sealing* tests/test_tflite_ops.py \
		tests/test_subgroup_counts.py tests/test_split_arithmetic.py
	$(ENV) python scripts/verify_determinism.py

## Task 1.6: start the FP32 baseline under nohup. Run it again to resume after a crash. It refuses
## a second copy and uncommitted training code; survives this shell, not a WSL shutdown.
train-baseline:
	@if pgrep -f '[s]rc.train --cell baseline' > /dev/null; then echo "already running; log: $(BASELINE_LOG)"; exit 1; fi
	@if [ -n "$$(git status --porcelain -- src configs pyproject.toml uv.lock)" ]; then echo "commit the training code first"; exit 1; fi
	@source scripts/env.sh; nohup python -u -m src.train --cell baseline --head softmax --seed 1 < /dev/null >> $(BASELINE_LOG) 2>&1 & echo "started, pid $$!"; sleep 20; kill -0 $$! 2> /dev/null || { echo "it died at startup; log: $(BASELINE_LOG)"; exit 1; }
	@echo "log: $(BASELINE_LOG)"
	@echo "watch it with: tail -f $(BASELINE_LOG)"

## Task 2.3: start Teacher A seed 1 under nohup, without the determinism flags (DECISIONS.md
## 2026-11-02). Run it again to resume. It refuses a second copy and uncommitted training code.
train-teacher:
	@if pgrep -f '[s]rc.train_teacher --cell teacher_a' > /dev/null; then echo "already running; log: $(TEACHER_LOG)"; exit 1; fi
	@if [ -n "$$(git status --porcelain -- src configs pyproject.toml uv.lock)" ]; then echo "commit the training code first"; exit 1; fi
	@source scripts/env.sh; $(TEACHER_ENV) nohup python -u -m src.train_teacher --cell teacher_a --objective ce --seed 1 < /dev/null >> $(TEACHER_LOG) 2>&1 & echo "started, pid $$!"; sleep 30; kill -0 $$! 2> /dev/null || { echo "it died at startup; log: $(TEACHER_LOG)"; exit 1; }
	@echo "log: $(TEACHER_LOG)"
	@echo "watch it with: tail -f $(TEACHER_LOG)"

## Score the selected Teacher A like the baseline; wv_test stays sealed.
eval-teacher:
	$(ENV) $(TEACHER_ENV) python -m src.evaluate_teacher artifacts/teacher_a_s1_fp32.keras --cell teacher_a --seed 1
	$(ENV) $(TEACHER_ENV) python -m src.evaluate_teacher artifacts/teacher_a_s1_fp32.keras --cell teacher_a --seed 1 --split wv_validation
	$(ENV) python scripts/teacher_report.py

## Teacher B seed 1 (focal), after Teacher A seed 1: selection reads A's history (DECISIONS.md).
train-teacher-b:
	@if pgrep -f '[s]rc.train_teacher --cell teacher_b' > /dev/null; then echo "already running; log: $(TEACHER_B_LOG)"; exit 1; fi
	@if [ -n "$$(git status --porcelain -- src configs pyproject.toml uv.lock)" ]; then echo "commit the training code first"; exit 1; fi
	@source scripts/env.sh; $(TEACHER_ENV) nohup python -u -m src.train_teacher --cell teacher_b --objective focal --seed 1 < /dev/null >> $(TEACHER_B_LOG) 2>&1 & echo "started, pid $$!"; sleep 30; kill -0 $$! 2> /dev/null || { echo "it died at startup; log: $(TEACHER_B_LOG)"; exit 1; }
	@echo "log: $(TEACHER_B_LOG)"

eval-teacher-b:
	$(ENV) $(TEACHER_ENV) python -m src.evaluate_teacher artifacts/teacher_b_s1_fp32.keras --cell teacher_b --seed 1
	$(ENV) $(TEACHER_ENV) python -m src.evaluate_teacher artifacts/teacher_b_s1_fp32.keras --cell teacher_b --seed 1 --split wv_validation

## Gate 1 (§15): the footprint and evaluator tests, then the decision from results files.
p1-gate:
	$(ENV) python -m pytest -q tests/test_model_size.py tests/test_quant_export.py \
		tests/test_evaluate.py tests/test_gate1.py tests/test_vww_reader.py tests/test_vww_manifest.py \
		tests/test_sealing.py tests/test_checkpoint.py
	$(ENV) python -m src.gate1

## Full gate (§13.5): lint -> format -> types -> tests with coverage -> determinism.
ci:
	$(ENV) ruff check src scripts tests
	$(ENV) ruff format --check src scripts tests
	$(ENV) mypy --strict src/metrics src/losses
	@source scripts/env.sh; rm -f .coverage; failed=0; for f in tests/test_*.py; do \
		code=0; python -m pytest -q --cov=src --cov-append -m "not heavy" "$$f" --cov-report= || code=$$?; \
		[ $$code -eq 5 ] && code=0; [ $$code -ne 0 ] && { echo "FAILED: $$f"; failed=1; }; \
	done; python -m coverage report --include="src/*" | tail -1; [ $$failed -eq 0 ] || exit 1
	$(ENV) python -m pytest -q -m heavy
	$(ENV) python -m pytest -q tests/test_metrics_*.py \
		--cov=src/metrics --cov-branch --cov-report=term-missing --cov-fail-under=100
	$(ENV) python scripts/check_unsourced_numbers.py
	$(ENV) python scripts/verify_determinism.py
	$(ENV) python scripts/verify_pipeline_determinism.py
	$(ENV) python scripts/verify_training_determinism.py
	$(ENV) python scripts/verify_training_determinism.py --kd

## §12.7: no hand-typed metric in paper/ (no TF — safe during the dataset fetch).
check-numbers:
	$(ENV) python scripts/check_unsourced_numbers.py

## §13.4 floor on src/metrics alone (numpy only — safe to run during the dataset fetch).
metrics:
	$(ENV) python -m pytest -q tests/test_metrics_*.py \
		--cov=src/metrics --cov-branch --cov-report=term-missing --cov-fail-under=100
