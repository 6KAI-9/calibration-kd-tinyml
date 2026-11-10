#!/usr/bin/env bash
# One KD student end to end, detached-safe and re-run safe (DECISIONS.md 2026-11-10, KD entry):
#   teacher logit cache (built once) -> 100-record live spot check -> KD determinism check
#   -> KD student (resumes) -> full_int8 export -> evaluation on VWW test and WV validation.
# Usage (inside WSL, repo root): bash scripts/run_kd_chain.sh c1 teacher_a_s1_fp32 [seed]
# Normally started as: setsid nohup bash scripts/run_kd_chain.sh ... >> artifacts/<cell>_chain.log
set -euo pipefail
if [ $# -lt 2 ]; then
  echo "usage: run_kd_chain.sh CELL TEACHER_STEM [SEED]" >&2
  exit 2
fi
CELL="$1"; TEACHER="artifacts/$2.keras"; SEED="${3:-1}"
CACHE="artifacts/logits/$2.npz"
STUDENT="artifacts/${CELL}_s${SEED}_fp32.keras"
INT8="artifacts/${CELL}_s${SEED}_int8_cleanrep.tflite"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ -n "$(git status --porcelain -- src configs scripts pyproject.toml uv.lock)" ]; then
  echo "commit the training code first" >&2
  exit 1
fi
step() { echo "=== $(date -u +%FT%TZ) $*"; }
source scripts/env.sh

step "cache $TEACHER"
[ -f "$CACHE" ] || CKD_TEACHER_NO_DETERMINISM=1 python -m src.logit_cache build "$TEACHER"
step "spot check"
CKD_TEACHER_NO_DETERMINISM=1 python -m src.logit_cache check "$TEACHER"
step "KD determinism check"
python scripts/verify_training_determinism.py --kd
step "train $CELL seed $SEED from $TEACHER"
python -m src.train --cell "$CELL" --head softmax --seed "$SEED" --teacher "$TEACHER"
step "export $STUDENT"
python -m src.quant.export "$STUDENT" --cell "$CELL" --seed "$SEED"
for artifact in "$STUDENT" "$INT8"; do
  for split in vww_test wv_validation; do
    step "evaluate $artifact on $split"
    python -m src.evaluate "$artifact" --cell "$CELL" --seed "$SEED" --split "$split"
  done
done
step "CHAIN DONE $CELL"
