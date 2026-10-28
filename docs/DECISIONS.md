# DECISIONS

Every change to a locked value in ROADMAP.md §2 gets an entry here: what changed, why,
and which results it invalidates. Append only.

---

## 2026-10-28 — Framework locked: TensorFlow / Keras end to end

PyTorch -> ONNX -> TFLite is brittle at exactly the two points this project measures:
a custom Dirichlet head and INT8 quantization. A conversion artefact would be
indistinguishable from a real calibration effect.
ExecuTorch / PT2E considered and rejected: PT2E uses a different quantization scheme,
which breaks comparability with the MLPerf Tiny reference numbers that Gate 1 depends on.

Invalidates: nothing (pre-code).

---

## 2026-10-28 — Training set moved from VWW to Wake Vision `train_quality`

`train_large` carries 15.2% label error; `train_quality` 6.8%.
Label noise corrupts a calibration measurement more severely than an accuracy
measurement, because the Dirichlet KL regulariser spends capacity fighting wrong
ground truth.

Consequence: no published MobileNetV1 x0.25 number exists on Wake Vision. Gate 1 is
therefore anchored on the VWW test set (MLPerf Tiny reference, ~86%). Wake Vision test
accuracy is recorded, not gated, on the first run.

Source: Wake Vision arXiv:2405.00892 Table 2; TFDS wake_vision catalog.
Invalidates: nothing (pre-code).

---

## 2026-10-28 — Reference values verified against primary sources

See ROADMAP.md §10. Split counts, subgroup counts (Table 5) and the MLPerf Tiny
VWW row (Table 1) all reproduce from source.

Rejected as unverifiable: a "83.5-85.4%" MobileNetV1 x0.25 band; a 293.8 KB model
size. The 84.9% / 88.6% figures in circulation are MobileNetV2 x0.25, a different
architecture from this project's student.

Invalidates: nothing (pre-code).

---

## OPEN — subsampling `train_quality`

1.25M images at 224x224 through ResNet-50 is a one-time teacher-logit caching cost,
but not a small one on 8 GB. A deterministic stratified subsample makes the budget
comfortable and breaks comparability with the published anchor.

DECIDE BEFORE LOOP 2. Record size and seed here. Agent must not choose this alone.

---

## 2026-10-28 — Environment runs in WSL2 Ubuntu, not native Windows

TensorFlow has shipped no native-Windows GPU build since 2.10. A native env would train on
CPU, making teachers and the seed sweep impractical on the §3 hardware (single 8 GB GPU).
Chosen by the user over native TF 2.10 (forces Python ≤3.10, old converter) and native CPU.

- Python 3.12 is uv-managed inside WSL (`.python-version`), not the distro's interpreter.
- The venv lives on WSL ext4 at `$HOME/.venvs/calibration-kd-tinyml`
  (`UV_PROJECT_ENVIRONMENT`), not in the repo on `/mnt/c` — cross-filesystem I/O is slow.
- The repo stays on `C:\` (seen as `/mnt/c/...` from WSL). `.gitattributes` forces LF and
  stores `manifests/*.json` byte-exact so the §6.3 hash survives a Windows checkout.

Invalidates: nothing (pre-code).

---

## 2026-10-28 — Dependencies added at bootstrap (ROADMAP §0.3)

One line each, per §1.1.

- `tensorflow[and-cuda]` — the locked framework (§5); the `and-cuda` extra ships pip CUDA/cuDNN
  so the GPU stack is pinned in `uv.lock` rather than in the OS.
- `keras` — model definition API (§7), listed separately by §0.3.
- `numpy` — array interchange with TF and the determinism byte comparison.
- `polars` — manifest and results tables (§7; Pandas only at boundaries).
- `pyyaml` — config schema loading (§8.2).
- `hypothesis` — property tests carrying the §13.2 invariants.
- `pytest` — test runner for every gate command.
- dev: `ruff` — lint + format gate (§13.5). `mypy` — strict typing on `src/metrics`,
  `src/losses`. `pytest-cov` — coverage floors (§13.4).

Invalidates: nothing (pre-code).

---

## 2026-10-28 — Workaround: TF 2.21.0 wheel cannot find cuSOLVER (`scripts/env.sh`)

With `tensorflow[and-cuda]==2.21.0`, `tf.config.list_physical_devices("GPU")` returned `[]`.
Diagnosis: `libtensorflow_framework.so.2` (which dlopens the CUDA libraries) carries RUNPATH
entries for every `nvidia/*/lib` except `cusolver`; `libcusolver.so.11` fails to load
("No such file or directory") and TF skips GPU registration without raising. The file itself
is intact and its own dependencies resolve.

Fix: `scripts/env.sh` prepends `nvidia/cusolver/lib` to `LD_LIBRARY_PATH`; every `make`
target sources it. Not a venv-local patch, so it reproduces from `uv.lock`. Revisit on any TF
upgrade — delete the block if `GPU:0` appears without it.

Invalidates: nothing (pre-code).
