# CALIBRATION-KD-TINYML — AUTONOMOUS BUILD ROADMAP

Calibration-aware knowledge distillation for uncertainty-aware person detection on
microcontrollers. DL course project (100 marks) + research paper. VIT-AP, Kaustav
Chakraborty (24BCE7822), solo.

**Precedence.** This file is the build contract. `CLAUDE.md` is its distillation and loads
into every session; when the two disagree, this file wins and `CLAUDE.md` gets fixed. When
this file and a cited primary source disagree, **the primary source wins** — record the
divergence in `docs/DECISIONS.md` and correct this file in the same commit.

---

## 0. BOOTSTRAP PROTOCOL — do this first, in this order

```bash
# 0.1 — Version control before anything else
cd ~/Desktop/calibration-kd-tinyml
git init && git add -A && git commit -m "chore: bootstrap from roadmap"

# 0.2 — Distillation file must exist and must be current
#       CLAUDE.md is regenerated from this file whenever §3 or §5 change.

# 0.3 — Environment, pinned
uv init && uv add tensorflow keras numpy polars pyyaml hypothesis pytest
uv add --dev ruff mypy pytest-cov
python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"

# 0.4 — Determinism, verified not assumed
#       scripts/verify_determinism.py trains 2 steps twice at one seed and asserts
#       bit-identical weights. If it fails, nothing downstream is reproducible.
```

**0.5 — Record the environment.** `docs/STATE.md` §0 captures: TF version, CUDA/cuDNN
versions, GPU model and VRAM, OS. A calibration result that cannot be tied to a stack is
not a result.

**0.6 — Read `docs/DECISIONS.md` before proposing any locked value change.** Four decisions
are already closed there. Reopening one needs an ADR entry, not an argument in chat.

---

## 1. THE AUTONOMOUS EXECUTION LOOP

Task-granular, not phase-granular.

1. Read `docs/STATE.md` → select the next unblocked task.
2. **Write the acceptance test first. Watch it fail.** A task without a failing test is a
   wish, not a task.
3. Implement — typed, docstringed, **under 400 lines per module**.
4. Run that task's *exact* gate command. Capture stdout, stderr, exit code. **Exit code 0 or
   it failed.**
5. **PASS** → conventional commit → update `docs/STATE.md` and the phase checkbox. All phase
   tasks green → run the phase gate → `git tag -a phase-N-green -m "<gate command> exit 0"`.
6. **FAIL** → diagnose, add a minimal reproducing test, patch, rerun. **Max 3 cycles.** On
   the 2nd failure load `engineering:debug` before attempting the 3rd. On the 3rd: STOP,
   write `docs/BLOCKERS.md` (exact failing command, full traceback, three hypotheses tried,
   minimal repro, what human input is needed), move to an independent task. Never block the
   whole build on one stuck task.

**One phase per session.** `docs/STATE.md` is the handoff contract — if it does not fully
describe where you are, it is wrong.

### 1.1 Forbidden actions — non-negotiable

- Never weaken, skip, `xfail`, comment out, or narrow a failing test to make a suite pass.
- Never mock, stub, or patch the unit actually under test.
- Never hardcode an expected value copied out of a possibly-wrong program output. Derive it
  independently, from a published constant, or hand-compute it.
- **Never hand-write a metric into any document.** Numbers enter `docs/` and `paper/` only
  by programmatic copy from `results/*.json` (§12.7). CI greps for unsourced numeric
  patterns and fails the build. This rule exists because this project was nearly started on
  three fabricated accuracy figures — see §2.3.
- **Never touch a sealed split.** `wv_test` and every `wv_test_*` slice are sealed until P5.
  The loader raises from every caller until `SHIFT_UNSEALED` is set, which only the P5 commit
  tagged `shift-unsealed` does. No argument, environment variable or CLI option opens it.
- Never modify `manifests/splits_v1.json` after its hash is committed.
- Never `git commit --no-verify`. Never force-push `main`.
- Never add a dependency without a one-line justification in `docs/DECISIONS.md`.
- Never declare a phase green without the gate command's exit code 0 in the transcript.
- Never let a `TODO`, `FIXME`, `pass  # implement later`, or `raise NotImplementedError`
  survive into a phase-green tag.
- Never report a calibration improvement without its seed spread alongside it.

### 1.2 Context budget

One phase per session. Do not read `docs/STATE.md`'s full history — read its Current phase
block and the checkboxes for the phase you are in. Do not re-read this roadmap end to end
each session; `CLAUDE.md` plus the current phase's section is the working set.

---

## 2. CRITICAL REVIEW OF THE SOURCE MATERIAL — what was kept, cut, and why

Three advisory documents fed into this plan. All three were partly wrong. Their corrections
are recorded here so an agent does not reintroduce them.

### 2.1 Kept

- **The loop-and-gate topology** rather than a linear schedule. A silent bug in P1 that only
  surfaces at P5 is the realistic way this project dies.
- **The quantization smoke test moved early** (§11.4). Free, and catches converter
  incompatibility before any training depends on it.
- **The hashed split manifest** (§6.3). Stronger than directory globbing; adopted verbatim.
- **Shift-mixed rep-dataset drawn from `validation`, with indices excluded from clean
  validation metrics** (§11.3). Correct, and the detail that keeps Table 3 clean.

### 2.2 Cut, with reasons

- **Logit-boundary decoupling as a *replacement* for the full-INT8 head.** It was framed as
  guaranteeing that measured calibration change comes from the backbone — "the actual
  scientific question." It is not the question (§4). The deployed artifact includes its
  head. Both variants ship (§11.2); the gap between them is a finding, not contamination.
- **Feature-level distillation** as the KD formulation for the evidential cells. It severs
  the output distribution from the transfer path, and the output distribution is where
  calibration lives (§9.4). Rejected in writing so it is not reintroduced as a stability fix.
- **ExecuTorch / PT2E as a third framework path.** Different quantization scheme, breaks
  comparability with the MLPerf Tiny anchor that §15 Gate 1 depends on. The stated motive —
  not wanting to rewrite PyTorch intuition into Keras — assumed sunk cost that does not
  exist; nothing had been written.
- **Asking an untrained model about dynamic ranges.** Random weights give unrepresentative
  logit distributions. Op support is a P0 question; ranges are a P3 question (§11.4).
- **Dropping thin subgroup bins.** Age: Older is the only older-adult slice on a fairness
  axis. It is reported under restricted metrics with N printed (§12.4), not deleted.

### 2.3 Fabricated figures — do not reintroduce

An advisory document supplied these with confident citations. None verify:

| Claimed | Reality |
| --- | --- |
| MobileNetV1 ×0.25 scores 83.5–85.4% on VWW | Unsourceable. MLPerf Tiny states ~86%. |
| TFLite model size 293.8 KB | Unsourceable. Published figure is 325 KB. |
| MobileNetV1 ×0.25 gets 84.89% on Wake Vision | That is MobileNet**V2** ×0.25. No V1 ×0.25 number exists for Wake Vision. |
| Wake Vision "Table 4.5", "Table 4.2" | Tables 5 and 6. |
| `train_large` label error 9.8–15.2% | 15.2%. |

The split counts and subgroup counts in the same document *did* verify exactly. Correct
content with invented locators is the dangerous combination — it survives a skim and dies
under a reviewer. §21 holds the verified set; nothing enters a document from memory.

---

## 3. BINDING CONSTRAINTS — read before planning anything

- **The build runs on an Active Development Sequence, not the calendar.** "P3" is a position
  in the build order, never a date. A gap in activity **pauses** the sequence; it does not
  fast-forward it. Never compute how far behind the build is from elapsed wall time, never
  propose a scope cut on that basis. The §16 cut order and its never-cut three stand on
  their own. The course deadline is fixed externally and is not a planning input to the
  sequence.
- Report progress as **tasks completed within the current phase**, and as what is green and
  reproduced. That is the only progress metric a sequential build admits.
- **8 GB VRAM, single GPU.** Teacher training uses gradient accumulation. No multi-GPU
  assumptions anywhere.
- **Solo project.** No API contract to freeze, no parallel workstreams. The cost of a stuck
  task is the whole build, which is why §1 step 6 caps repair at three cycles.
- **The paper is a deliverable, not an afterthought.** Writing starts at P4, in parallel
  with the seed sweep, not after it.

---

## 4. WHAT THIS PROJECT IS — the one-paragraph thesis

A tiny person-detection model that reports honest confidence in one forward pass. Knowledge
distillation is established for transferring accuracy from a large teacher to a small
student; whether it transfers **calibration** is not, and whether that survives INT8
quantization is essentially unmeasured — TinyML reports top-1 accuracy before and after
compression, not reliability. This project measures calibration through distillation,
through quantization, and under deployment shift, with the deployed INT8 artifact as the
unit of analysis. **The contribution is a measurement, not a method.**

---

## 5. SCOPE — locked decisions. Relitigating any of these needs an ADR.

| Locked | Value |
| --- | --- |
| Framework | TensorFlow / Keras end to end. No PyTorch, no ONNX, no ExecuTorch. |
| Student | MobileNetV1, width ×0.25, 96×96×3, 2 classes |
| Teacher | ResNet-50, ImageNet-pretrained, 224×224 |
| Task | Binary single-label, person / no-person |
| Training data | Wake Vision `train_quality` parts 0–1 of the Hugging Face mirror (104,020 imgs; split-level label error 6.8%) — the §5.2 frame |
| Banned | Wake Vision `train_large` (15.2% label error) |
| Primary eval | Wake Vision `test` (55,763) |
| Anchor eval | VWW test — the only split with a published V1 ×0.25 reference |
| Shift eval | Wake Vision `test` subgroup slices, sealed until P5 |
| Rep-dataset source | Wake Vision `validation` slices (18,582). Never `test`. |
| Evidence activation | **ReLU**. Not softplus, not exp. |
| Quantization | TFLite post-training INT8. QAT only if Gate 1 fails twice. |
| KD target for evidential cells | Dirichlet expected probability `p̂ = α/S` (§9.4) |
| Seeds | 3 per cell, each paired with its own teacher (§10). All reported numbers mean ± std. |
| No pre-declared target | No ">90% accuracy" or ">2 point ECE gain" anywhere. The measurement is the deliverable; a negative result is a result (§19.4). |

### 5.1 Why Wake Vision rather than VWW

`train_large` carries 15.2% label error, `train_quality` 6.8%. Label noise corrupts a
*calibration* measurement far more severely than an accuracy measurement, because the
Dirichlet KL regulariser spends capacity fighting wrong ground truth. The noisy split is
disqualified regardless of its effect on accuracy.

Consequence: no published MobileNetV1 ×0.25 number exists on Wake Vision. The only V1 ×0.25
anchor is MLPerf Tiny's ~86% on VWW. Gate 1 is therefore defined on **VWW test**, and the
Wake Vision **validation** number is recorded but not gated on the first run: `test` stays
sealed until P5 (§6.4).

### 5.2 Two decisions, not one — resolved 2026-10-28, figures corrected same day

Earlier drafts treated "subsample `train_quality`" as a single decision. It is two, with
different reversibility, and conflating them was an error. See `docs/DECISIONS.md`,
"CORRECTION: acquisition figures, download frame, and the link cap".

**Download frame — DECIDED (user).** `validation` + `test` in full, plus `train_quality`
parts 0–1 of the Hugging Face mirror: 60 shards, 27.89 GiB, **104,020 examples**. Gate 1 is
anchored on VWW, whose training data comes from a 115k-image COCO2014 pool with the 8k
minival held out (arXiv:1906.05721); full `train_quality` was never required by the gate.
The full split is not on the mirror anyway — `part_21` is missing (1,196,221 of 1,248,230)
— and at ~320 GiB it would take ~2 days at the link cap (§6.0).

**Training decision — DEFERRED to P2.** `subsample: null` stays in the config and means
*no subsampling within the frame*. If teacher-logit caching proves too slow on the hardware,
subsample in the loader at P2 and record size and seed in `docs/DECISIONS.md` then.
**The agent must not choose this alone** (§17).

---

## 6. DATA

### 6.0 Acquisition — Hugging Face parquet shards, not TFDS

TFDS lists `wake_vision` at **239.25 GiB** and does not serve prepared files for it: a
validation-only `tfds.load` builds from source via Dataverse and fetches the banned
`train_large` CSV first. That route is dead.

`Harvard-Edge/Wake-Vision` on Hugging Face stores each split as parquet shards:
`data/validation-000NN-of-00011.parquet` (4.93 GiB), `data/test-000NN-of-00032.parquet`
(14.74 GiB), and `train_quality` as 23 parts × 30 shards
(`data/train_quality_part_P-000NN-of-00030.parquet`, ~14 GiB and 52,010 examples per part;
`part_21` is missing). A dropped connection costs one shard, not a restart.

**Fetch order:** `validation` + `test` first (43 shards, 19.67 GiB) — all P0 needs — then
`train_quality` parts 0–1 (60 shards, 27.89 GiB) in the background. ~7 h in total.

**Link cap.** Downloads run at ~1.75–2.0 MB/s total, and parallel tools (`hf_transfer` ×16,
`aria2c -x16`) do not raise it — measured, in `docs/DECISIONS.md`. Do not spend effort
optimising the fetch.

`manifests/splits_v1.json` records the exact shard list and per-shard SHA-256 in its
provenance block, so the §6.3 hash stays verifiable against a known acquisition.

**`build_manifest.py` must not assume a TFDS directory layout.**

### 6.1 Splits (verified, §21)

| Split | Examples | Label error | Use |
| --- | --- | --- | --- |
| `train_large` | 5,760,428 | 15.2% | **banned** |
| `train_quality` | 1,248,230 | 6.8% | training |
| `validation` | 18,582 | 2.2% | model selection, rep-dataset |
| `test` | 55,763 | 2.2% | **sealed until P5** |

### 6.2 Preprocessing, locked

96×96 student, 224×224 teacher. Normalization `[-1,1]` (MobileNet convention). Augmentation:
random horizontal flip + random resized crop, nothing else. Channel order RGB.

`scripts/dump_batch.py` writes one augmented batch at seed 42 to `artifacts/batch_s42.npz`
and asserts the pixel range. This file is the single source of truth for "what the model
actually sees" and is checked whenever accuracy is unexpectedly low (§15 Gate 1 loop-back).

### 6.3 The manifest

`scripts/build_manifest.py` → `manifests/splits_v1.json`: exact relative paths, labels, and
all five subgroup tags per record. SHA-256 the file; hardcode the hash in
`configs/experiment_schema.yaml`. **The loader reads only the manifest.** No directory
globbing anywhere in `src/data/`.

### 6.4 Sealing

`src/data/sealing.py` is default-deny: any request for an entry of `sealed_splits` raises
`RuntimeError` from every caller, `evaluate.py` included. The loader also checks each shard's
own split. Tested by `test_sealing_raises`. Unsealing happens once, at P5, by a single committed
flag, `SHIFT_UNSEALED` in `sealing.py`, and the commit that sets it is tagged `shift-unsealed`.

---

## 7. TECHNOLOGY STACK

| Layer | Choice | Reason |
| --- | --- | --- |
| Framework | TensorFlow 2.x / Keras | TFLite is first-party; MLPerf Tiny tooling is TF-native |
| Deployment | TFLite + TFLite Micro interpreter | The only path that keeps the MLPerf anchor valid |
| Data | `tf.data` from manifest; Polars for manifest/results | Polars for tabular, not Pandas |
| Config | YAML + `pyproject.toml`, `uv` lockfile | One schema, §8.2 |
| Tests | `pytest` + `hypothesis` | Property tests carry the invariants, §13.2 |
| Lint/types | `ruff`, `mypy --strict` on `src/metrics/` and `src/losses/` | Those two are where a silent bug becomes a wrong paper |

Python 3.12. Files under 400 lines; split by responsibility when a module crosses it.

---

## 8. REPOSITORY LAYOUT

```
calibration-kd-tinyml/
├── CLAUDE.md                   # operating instructions, loads every session
├── README.md
├── docs/
│   ├── ROADMAP.md              # this file — the build contract
│   ├── STATE.md                # ledger: phase, checkboxes, last green SHA, next action
│   ├── DECISIONS.md            # append-only ADR log
│   └── BLOCKERS.md             # escalations after a 3-strike repair failure
├── configs/
│   ├── experiment_schema.yaml  # schema + manifest SHA-256
│   ├── base.yaml
│   ├── teacher_a.yaml / teacher_b.yaml
│   └── cells/{c1,c2,c3,c4}.yaml
├── manifests/splits_v1.json
├── src/
│   ├── data/      loader.py  augment.py  sealing.py
│   ├── models/    student.py  teachers.py  evidential_head.py
│   ├── losses/    ce.py  focal.py  label_smoothing.py  edl.py  kd.py
│   ├── quant/     export.py  rep_dataset.py  variants.py
│   ├── metrics/   ece.py  proper_scores.py  risk_coverage.py  baselines.py
│   ├── train.py  sweep.py  evaluate.py
├── scripts/       build_manifest.py  audit_subgroups.py  test_tflite_ops.py
│                  dump_batch.py  verify_determinism.py  collect_results.py
├── tests/
├── artifacts/     # .keras, .tflite, logit cache — gitignored
├── results/       # one JSON per run — committed
└── paper/
```

### 8.1 Artifact naming

```
{cell}_{seed}_{precision}_{rep}.{ext}
c4_s1_fp32.keras
c4_s1_full_int8_cleanrep.tflite
c4_s1_boundary_int8_cleanrep.tflite
c4_s1_boundary_int8_shiftrep.tflite
```

Every `results/*.json` records: cell, seed, precision, rep-dataset source, manifest SHA, git
commit SHA, TF version, timestamp. A distilled student's result also records its teacher's
objective and seed and the SHA-256 of the teacher checkpoint and logit cache. A result without a
commit SHA is not a result.

### 8.2 Config schema — every key present from P0

```yaml
run:
  cell: c4
  seed: 1
  manifest_sha256: "<locked in P0>"
data:
  train_split: wv_train_quality
  val_split: wv_validation
  anchor_eval: vww_test
  primary_eval: wv_test
  subsample: null                 # or {size: N, seed: K} — §5.2
  sealed_splits: [wv_test, wv_test_lighting, wv_test_distance,
                  wv_test_depiction, wv_test_gender, wv_test_age]
  student_res: 96
  teacher_res: 224
  normalization: "[-1,1]"
  horizontal_flip: true          # §6.2; DECISIONS.md augmentation entry
  crop_axis_fraction: [0.9, 1.0] # per-axis kept fraction (MLPerf VWW reference)
model:
  student: mobilenet_v1_025
  head: evidential                # softmax | evidential
  evidence_activation: relu
train:                           # §14 P1; DECISIONS.md 2026-10-29 amendments
  optimizer: adam                # fresh optimizer per stage, as the reference recompiles
  batch_size: 32
  stages:
    - {epochs: 20, learning_rate: 1.0e-3}
    - {epochs: 10, learning_rate: 5.0e-4}
    - {epochs: 20, learning_rate: 2.5e-4}
teacher:
  seeds: [1, 2, 3]                 # paired with student seeds, §10
  checkpoint: artifacts/teacher_{objective}_s{seed}.keras
  objective: focal                # ce | focal | label_smoothing
  focal_gamma: 2.0
  label_smoothing: 0.05
kd:
  enabled: true
  target: expected_probability     # §9.4 — feature_level is BANNED
  temperature: 4.0
  lambda_kd: 0.5
edl:
  beta_max: 0.2
  kl_warmup_epochs: 5
  kl_ramp_epochs: 15
quant:
  variants: [full_int8, boundary_int8]
  rep_dataset: clean               # clean | shift_mixed
  rep_samples: 300
  rep_seed: 0                      # §11.3; DECISIONS.md 2026-10-31
```

Retrofitting this schema at P3 is how reproducibility dies. It exists complete at P0.

---

## 9. THE SCIENCE

### 9.1 What calibration means here

A model is calibrated if, across all predictions it makes at confidence `c`, it is correct
about `c` of the time. Accuracy asks whether it is right. Calibration asks whether it knows
how right it is. The deployment argument: a miscalibrated tiny model gives the downstream
system no signal that it should re-capture, hand off, or wake a larger model.

### 9.2 Why not the standard uncertainty methods

| Method | Forward passes | Extra memory | Viable at 325 KB |
| --- | --- | --- | --- |
| MC Dropout | 20–50× | none | No — latency and energy |
| Deep ensembles | N× | N× weights | No — will not fit |
| Temperature scaling | 1× | 1 scalar | Yes, but post-hoc and fitted on clean data |
| Evidential head | 1× | none | Yes — trained in |

MC Dropout and temperature scaling are **implemented as baselines** (§12.3), not dismissed.

### 9.3 The evidential head

Softmax normalizes to one, so it must distribute confidence regardless of how unfamiliar the
input is. An evidential head predicts non-negative evidence `e_k` via **ReLU**, sets
concentration `α_k = e_k + 1`, and `S = Σα`. Low total evidence gives a wide Dirichlet, read
directly as high uncertainty. Uncertainty becomes a trained property of the network rather
than a wrapper.

ReLU is chosen over softplus and exp specifically because it is piecewise linear and
quantizes cleanly — it removes most of the INT8 lookup-table hazard before any engineering
is needed for it.

Start from a tested EDL reference implementation. **Do not write the loss from the paper
unassisted** — the binary case is a Beta distribution and is known to be unstable.

### 9.4 The KD formulation — locked

```
L = (1 - λ_kd) · L_EDL(α, y)
  + λ_kd · τ² · KL( teacher_softmax(z_T/τ) ‖ p̂ )
  + β_t · KL( Dir(α̃) ‖ Dir(1,1) )
```

where `p̂ = α/S` and `β_t` follows the warmup/ramp in §8.2.

**Feature-level distillation is banned.** Matching the penultimate embedding and letting the
EDL loss own the output layer severs the output distribution from the transfer path — and
the output distribution is exactly what "does calibration transfer" is asking about. It is
the safer engineering choice and the worse experiment. Substituting it to fix instability
requires an ADR and changes what the project measures.

### 9.5 The framing a reviewer will attack

Your teachers are softmax models. They have no evidence to transfer, only a probability
vector. **"Calibration transfer" here means transferring the sharpness profile of the
teacher's probabilities, not its uncertainty representation.** This sentence goes in the
paper's formulation section. Do not improvise it in a review.

---

## 10. THE EXPERIMENT GRID

| Cell | Teacher objective | Student head | Isolates |
| --- | --- | --- | --- |
| C1 | Standard CE | Softmax | reference |
| C2 | Standard CE | Evidential | the head |
| C3 | Calibration-aware | Softmax | the teacher |
| C4 | Calibration-aware | Evidential | proposed |

**All four cells are distilled. There is no non-KD arm.** An advisory document described the
grid as "Baseline vs KD × Softmax vs Evidential" — that is a different experiment and its
advice was aimed at it.

Each cell × {FP32, full_int8, boundary_int8} × {clean, shift} × 3 seeds.

**Teachers are paired with student seeds.** There are 3 teachers per objective (A: CE, B: focal),
seeds 1–3. Student seed s in C1/C2 distils from Teacher A seed s, and in C3/C4 from Teacher B seed
s, so seed spread covers teacher-instance variance (DECISIONS.md 2026-11-02).

**The teacher axis is a recipe.** It compares a "calibration-aware recipe" (focal loss plus ECE-based
checkpoint selection) with standard CE selected on accuracy, so a gap between them is never
attributed to focal loss alone.

---

## 11. QUANTIZATION PROTOCOL

### 11.1 Base

TFLite post-training INT8, int8 input/output. Representative dataset of 300 samples. QAT is
a fallback only, triggered by Gate 1 failing twice.

### 11.2 Two head variants — both mandatory

- **`full_int8`** — evidence → α → α/S entirely inside the quantized graph. This is the
  honest deployed artifact and it is what §4 claims to measure.
- **`boundary_int8`** — graph terminates at the ReLU evidence output; α/S computed in float32
  on the host after dequantization using the output tensor's scale and zero-point. For two
  classes this is two float divisions, microseconds, zero extra RAM.

The gap between them is **Table 2**: "naively quantizing an evidential head costs X ECE;
decoupling at the logit boundary recovers it." That is a usable finding for anyone deploying
EDL on an MCU. Reporting only the boundary variant silently narrows the project's claim.
**An agent must not drop `full_int8` as an optimization.**

### 11.3 Representative datasets — two of them

- `cleanrep` — 300 images from clean `validation`.
- `shiftrep` — 300 images from `validation` subgroup slices (`dark`, `bright`, `far`,
  `person_depiction`). **Never from `test`.** Record the indices and **exclude them from
  clean-validation metrics**, or the ablation is scored on its own calibration set.

**Why this ablation is not optional.** INT8 ranges calibrated on clean data are tuned to
clean inputs, which is itself a candidate cause of degradation under shift — a confound
sitting directly under the headline result. Measuring it converts the confound into
**Table 3**.

### 11.4 The two converter tests, kept separate

- **P0, untrained model:** op support only. Does `TFLiteConverter` compile both head variants
  to pure INT8 with zero `SELECT_TF_OPS` fallbacks? Random weights answer this correctly.
- **P3, trained model:** dynamic ranges and ΔECE between variants. Random weights **cannot**
  answer this — the question needs real logit distributions.

Conflating these produces a confident wrong answer at P0.

---

## 12. EVALUATION PROTOCOL — the section that separates this from a class project

### 12.1 Metrics

| Metric | What it is there to catch |
| --- | --- |
| Accuracy / F1 | Sanity floor — the compressed student must still be usable |
| ECE, equal-width, 10 / 15 / 20 bins | Primary calibration measure |
| Adaptive (equal-mass) ECE, 15 bins | Avoids empty-bin artefacts |
| NLL, Brier | Proper scoring rules — penalise confident errors specifically |
| Risk–coverage, AURC | Whether the uncertainty is *usable* for selective prediction |
| Model size (KB), arena size | The deployment constraint, verified not assumed |
| **Δ of every metric under shift** | The actual result |

### 12.2 Multiple binning schemes are mandatory

ECE is a biased, high-variance estimator sensitive to bin count and placement. A conclusion
that holds under one binning and not another is not a conclusion. Report at least two; state
in the paper that conclusions were checked across schemes.

### 12.3 Baselines, at matched operating points

Temperature scaling (fitted on clean validation, as its method requires) and MC Dropout
(N=30). Both measured on the same artifacts, same splits, same metrics.

### 12.4 Subgroup reporting rules

The fine-grained axes slice different populations — lighting partitions all 18,582 validation
records (3,255 + 14,315 + 1,012), depictions sum to 9,291 (the **no-person** half — a person
in a painting is labelled no-person), distance covers only the person half, and gender and age
sum to neither. Operative N per slice comes from the manifest (§21 framing).

1. **Compute shift deltas per axis. Never pool across axes.** Pooling averages over different
   denominators and is meaningless.
2. **Print N in every table header.**
3. **No 15-bin equal-width ECE on any slice below ~1,000 test samples.** The list of slices
   this excludes is computed from the **measured test counts** in the manifest, not inherited
   from the paper (DECISIONS.md, subgroup ADR). By the paper's counts it would catch Age: Older
   (276), Age: Young (884) and Depiction: Person (978). Those slices get Brier, NLL, and 10-bin
   adaptive ECE only.
4. **Age: Older is reported, not dropped.** It is the only older-adult slice on a fairness
   axis; deleting it is a worse paper than reporting it with honest error bars.

### 12.5 Seeds and statistical validity

3 seeds per cell, each paired with its own teacher (§10). Every reported delta either exceeds the seed spread or is
explicitly labelled inconclusive. **A single-seed grid has no finding in it**, and a reviewer
can retire the paper in one line.

### 12.6 Cut seeds last

If compute runs short, cut cells before seeds (§16). A two-cell comparison with error bars is
publishable; an eight-cell grid without them is not.

### 12.7 Numbers enter documents programmatically

`scripts/collect_results.py` reads `results/*.json` and emits the LaTeX/Markdown tables.
Nobody types a metric into `paper/` or `docs/`. CI enforces it on `paper/` with
`scripts/check_unsourced_numbers.py`: generated tables must match a fresh regeneration,
and prose numeric literals need a definitional-constant marker. ROADMAP.md and DECISIONS.md
are out of the check's scope by design (DECISIONS.md).

---

## 13. TESTING MATRIX AND REGRESSION GATES

### 13.1 Behavioural matrix — every row is an automated test

| # | Behaviour | Test |
| --- | --- | --- |
| 1 | Sealed split raises from every caller | `test_sealing_raises` |
| 2 | Manifest hash matches config | `test_manifest_hash` |
| 3 | Lighting slices sum to 18,582 | `test_split_arithmetic` |
| 4 | Subgroup counts match §21 | `test_subgroup_counts` |
| 5 | Augmented batch in `[-1,1]` | `test_pixel_range` |
| 6 | Both head variants convert with zero `SELECT_TF_OPS` | `test_tflite_ops` |
| 7 | INT8 model ≤ 325 KB | `test_model_size` |
| 8 | Cached teacher logits match a live forward pass (100-sample spot check) | `test_logit_cache` |
| 9 | `shiftrep` indices disjoint from clean-val metric set | `test_rep_disjoint` |
| 10 | ECE of a perfectly calibrated synthetic predictor ≈ 0 | `test_ece_sanity` |
| 11 | ECE of a maximally overconfident predictor ≈ 1 | `test_ece_sanity` |
| 12 | The teacher opt-out from the determinism flags cannot reach student training | `test_teacher_flag_opt_out` |
| 13 | A KD student refuses a logit cache whose SHA-256 does not match | `test_logit_cache_hash` |

### 13.2 Property tests (`hypothesis`)

- `S = Σα ≥ K` always, for any input (ReLU evidence is non-negative).
- `p̂ = α/S` sums to 1 within float tolerance.
- Every ECE variant returns a value in `[0,1]`.
- Risk–coverage invariants (selective risk itself is **not** monotone in coverage — see
  DECISIONS.md): cumulative error count is non-decreasing in coverage; risk ∈ [0,1]; risk at
  full coverage equals the overall error rate; AURC ≥ the optimal AURC for the same
  predictions (excess AURC ≥ 0).
- A correction/quantization step never mutates the stored raw prediction.
- Fixed seed ⇒ byte-identical augmented batch and byte-identical initial weights.

### 13.3 Regression gates in CI

- **Size regression:** INT8 student never exceeds 325 KB.
- **Calibration regression:** a committed fixture predictor's ECE is stable to 1e-6. Guards
  against a refactor silently changing the metric and rewriting history.
- **Determinism regression:** `verify_determinism.py`, `verify_pipeline_determinism.py` and
  `verify_training_determinism.py` exit 0.

### 13.4 Coverage floors

**100% on `src/metrics/`** or the build fails — a bug there does not crash, it produces a
wrong paper. 90% on `src/losses/`. 70% elsewhere.

### 13.5 Full gate

`make ci` = `ruff check` → `ruff format --check` → `mypy src/metrics src/losses` →
`pytest -q --cov` → the determinism scripts (§13.3). Nothing merges to `main` red.

### 13.6 Every training configuration passes the two-process check

Training does not use `enable_op_determinism`: it serialises `tf.data` and disables XLA, and
the flags in `src/determinism.py` replace it. It also raised on any op without a deterministic GPU
kernel, and the flags do not do that everywhere: XLA refuses such an op when it compiles it, but
nothing refuses one outside XLA. This check takes over that guard.

**Every new training configuration must pass `scripts/verify_training_determinism.py` before its
first real run, as part of that task's acceptance test.** That means two fresh processes and a
hard kill then resume, on real shards, byte-identical in weights, optimizer state and epoch log,
with a different seed differing. The configurations known now:

| Configuration | Task |
| --- | --- |
| Softmax student | 1.6 |
| Softmax KD loss | 2.7 |
| Evidential head, EDL loss | 1.6b and 3.1 |
| Evidential KD | 3.2 |

**Teachers are exempt** and train without the flags, which make ResNet-50 at 224 unusably slow
(DECISIONS.md 2026-11-02). Their checkpoints and logit caches are hashed and are the
reproducibility boundary: students are bit-exact from the hashed cache, and retraining a teacher is
reproducible within tolerance. Teacher-instance variance is measured by the paired teacher seeds
(§10), not by retraining one teacher.

A configuration the script cannot yet express means extending the script within that task, not
skipping it. The flags turn off XLA's timing-based autotuning, so an idle GPU is the normal case.
`--load` is optional and often cannot start a second GPU process on this card (DECISIONS.md
2026-11-01); consider it again if the determinism flags or the TF version change.

---

## 14. PHASE PLAN — Active Development Sequence

Positions, not dates. The sequence advances when work advances.

### P0 — Scaffolding, split lock, op support
Repo, determinism verification, manifest + hash, sealing guard, subgroup audit, untrained
converter op test, full config schema.

**Runs entirely on `validation` + `test` (43 shards, 19.67 GiB).** Nothing in P0 reads
`train_quality`; parts 0–1 (60 shards) download in the background (§6.0). Do not idle the
build on them.
**Gate command:** `make p0` — runs every check in §15's Gate 0 table.

### P1 — Baseline (the gate everything rests on)
Data pipeline from manifest. FP32 MobileNetV1 ×0.25 on `train_quality`. INT8 PTQ. Evaluate
on VWW test **and** Wake Vision validation. Validation is recorded, not gated: if the VWW floor
fails, it tells a domain gap (validation healthy, VWW low) from a pipeline bug (both low).

**Carries the second half of the determinism check.** P0's `verify_determinism.py` covers
GPU kernel determinism only — the input pipeline did not exist when it was written. The
dominant nondeterminism source here is `tf.data`: shuffle buffers, parallel interleave, and
the §6.2 random crop and flip. P1 task 1.3b re-runs determinism end to end against the real
loader and asserts **byte-identical augmented batches**, not just weights (§13.2). A seeded
model with an unseeded input pipeline is a passing test and an irreproducible project.

**Risk-first spikes (DECISIONS.md 2026-10-29 roadmap amendments).** After 1.6's softmax baseline: **1.6b** — the evidential
student on hard labels only (no KD), same pipeline, one seed; report accuracy, ECE, S̄ and
collapse counts. **1.6c** — a throwaway end-to-end spike on a 20k-image subset, one seed,
few epochs, two quick teachers (CE, focal), KD, ECE: diagnostic only, never reported; does
the teacher axis show any signal before the full grid? Neither changes Gate 1.
**1.8b** — build the VWW test set (COCO2014 minival + the VWW labelling rule, §15 Gate 1).
**Gate command:** `make p1-gate`

### P2 — Teachers and softmax KD
3 Teacher A (CE), seeds 1–3, each **checkpoint selected on best validation accuracy**. 3 Teacher B
(**focal loss**), seeds 1–3, each **checkpoint selected on validation adaptive-ECE** within 1.0% of
the matched Teacher A seed's accuracy. A seed s trains before B seed s, so selection runs online and
no per-epoch weights are kept. P2 compute is re-estimated once the first real teacher's epoch time is known. Label smoothing is out of the
main grid — label-smoothed teachers distil worse (Müller, Kornblith & Hinton, NeurIPS 2019),
confounding "better calibrated" with "worse teacher"; at most an ablation. One hashed logit cache
per teacher; no KD student trains until its cache hash checks out.
All selection in this phase uses the in-definition validation frame (DECISIONS.md 2026-11-02).
**τ and λ_kd are chosen once, on C1, by validation NLL (never ECE), and held fixed across
all four cells** (DECISIONS.md 2026-10-29 roadmap amendments), once, on C1 student seed 1 from
Teacher A seed 1. C1 and C3 trained.
**Gate command:** `make p2-gate`

### P3 — Evidential head, metrics engine, trained range check
Dirichlet head with ReLU evidence and the §9.4 loss. Metrics module. Baselines. ΔECE between
the two INT8 head variants on a trained model.
**Gate command:** `make p3-gate`

### P4 — Grid and seeds (sealed splits still closed)
4 cells × 3 seeds, paired with teacher seeds (§10). Three TFLite exports per checkpoint. **Paper Sections 1–3 written in
parallel while the sweep runs.**
**Gate command:** `make p4-gate`

### P5 — Unseal, measure, tables
Unseal once (tag `shift-unsealed`). Evaluate all artifacts. Tables 1, 2, 3.
**Gate command:** `make p5-gate`

### P6 — Reliability diagrams, discussion, camera-ready
±1 std bands. Limitations including §9.5. Definition of done (§23).

### 14.1 Calendar annex (not a planning input)

At 15 hrs/week from 2026-10-28, P0 lands within days, P1 by mid-November, P2 by mid-December,
P3 by late December, P4–P5 by early January, P6 with buffer to late January. **This annex
exists for your own expectation-setting. The agent does not read it and does not cut scope
against it** (§3).

---

## 15. GATES AND LOOP-BACKS

### Gate 0 — P0

| Check | Pass |
| --- | --- |
| Manifest integrity | `shasum -a 256` matches config |
| Sealing | Sealed split request from any caller raises |
| Op support | Both head variants → pure INT8, zero `SELECT_TF_OPS` |
| Subgroup audit | Reproduces §21 counts exactly |
| Split arithmetic | Lighting slices sum to 18,582 |
| Determinism | `verify_determinism.py` exit 0 |

**Loop-back.** Counts do not match §21 → the manifest builder is reading the wrong split or
dropping records; fix before anything else, every downstream number depends on it. `DIV`
falls back to float in `full_int8` → try `RECIPROCAL` + `MULTIPLY`; if still failing, record
in `DECISIONS.md` that `full_int8` is partially-float and **say so in the paper** — do not
drop the variant.

### Gate 1 — P1, defined on VWW test

**VWW test** = the COCO2014 minival image ids (~8k), labelled *person* iff a person box
exceeds 0.5% of the image area — the source paper's definition (arXiv:1906.05721; build
rule and ids from `tensorflow/models`, DECISIONS.md 2026-10-29 roadmap amendments, item 4). Built by task 1.8b.

**Gate 1 is a pipeline sanity gate, not a reproduction claim** (DECISIONS.md 2026-10-29,
Gate 1 anchor). No published MobileNetV1 ×0.25 @ 96 number exists on minival: the VWW paper
plots but does not tabulate it, and the MLPerf reference was trained on a set that includes
COCO2014 val, with a different labelling rule. The floor is the only threshold; the Gate 1
report says plainly that the reference figures are on a different test set. Images whose
Flickr ids also appear in the training frame are excluded from minival, with the count
reported.

| Check | Pass |
| --- | --- |
| Hard floor | FP32 VWW test (minival, after Flickr-overlap exclusion) ≥ **80.0%** (MLPerf Tiny closed-division target). Below this the pipeline is broken, not underperforming. |
| INT8 drop | < 1.5% absolute vs FP32 |
| Size | ≤ **325 KB** |
| Wake Vision validation | **Recorded, not gated** — no published V1 ×0.25 number exists; `test` stays sealed until P5. Separates a domain gap (validation healthy, VWW low) from a pipeline bug (both low). |

**Loop-back**, in order of likelihood:
1. Person-area threshold mismatch between Wake Vision and VWW labelling conventions — you are
   training on one and anchoring on the other.
2. Representative dataset fed `[0,255]` uint8 where the model expects `[-1,1]` float32.
3. RGB/BGR channel order.
**Fails twice → §17 stop-and-ask.**

**Outcome (DECISIONS.md 2026-11-02).** The first run failed the floor and stays FAILED on
record. P1 closed by user decision on diagnostic evidence, with no `phase-1-green` tag. Validation
and test labels mean a person "present anywhere in the image"; `train_quality` excludes persons
under 5%.

### Gate 2 — P2

| Check | Pass |
| --- | --- |
| Selection frame | Every selection and Gate 2 figure uses the in-definition validation frame: negatives plus near- and medium-tagged positives (DECISIONS.md 2026-11-02). Full validation and the far slice are reported as shift |
| Teacher selection | A seed s: best validation accuracy. B seed s: lowest validation adaptive-ECE within 1.0% of A seed s's selected accuracy |
| Teacher separation (pre-registered) | Pass iff every B seed's adaptive-ECE is below every A seed's (complete rank separation, one-sided permutation p = 1/20 at 3 vs 3) **and** the mean gap is ≥1.5 points. Spread reported beside the gap |
| KD works | C1 and C3 beat the P1 baseline |
| Cache integrity | `test_logit_cache` and `test_logit_cache_hash` pass, for every teacher |

**Loop-back.** Teacher B not separated → sweep focal γ, capped at {1,2,3}, one γ across all seeds,
**re-select strictly on ECE**, re-cache. Selecting Teacher B on accuracy by habit destroys
the horizontal axis of the grid and is the single easiest mistake in this project.
Indistinguishable after a full sweep → §17 stop-and-ask.

### Gate 3 — P3

| Check | Pass |
| --- | --- |
| No evidence collapse | S̄ on correct predictions meaningfully above S̄ on incorrect; not S̄ ≈ 2 everywhere |
| Uncertainty is useful | AURC improves over C1 |
| Quant diagnostic | ΔECE between head variants logged to `results/` |

**Diagnostic: a `full_int8` export or TFLite Micro abort on an evidential student is a possible
symptom of evidence collapse.** ReLU evidence that is mostly zero gives degenerate quantization
scales, and TFLM aborts on those at any arena size, as it does on an untrained student
(DECISIONS.md 2026-11-01). Check the collapse counts (`src/metrics/evidence.py`) before debugging
the exporter.

**Loop-back.** Collapse → β_t = 0 for 5 epochs, linear ramp to 0.2 over 15. KD fighting EDL →
**λ_kd is not re-tuned per cell** (it is fixed across all four, chosen on C1); if collapse
persists after the annealing loop-back, §17 stop-and-ask. **Never fix this by switching to
feature-level KD** (§9.4).

### Gate 4 — P5

| Check | Pass |
| --- | --- |
| Statistical validity | Every reported delta exceeds seed std, or is labelled inconclusive |
| Binning robustness | Conclusions hold across ≥2 binning schemes |
| Per-axis | No pooled cross-axis deltas anywhere |
| Completeness | Tables 1, 2, 3 populated from `results/*.json` programmatically |

---

## 16. CUT ORDER

Strictly in this order. Do not improvise a different one.

1. Interactive web demo — **cut first, not a paper dependency**
2. Ablations outside the grid: τ-sensitivity, label-smoothed Teacher B
3. Age sub-axis, if P0's audit flags it unusable
4. Cells C2 and C3, collapsing to C1 vs C4
5. Seeds, teacher and student alike — **last resort.** Below 3 student seeds the paper has no
   claim. Two teacher seeds per objective is the floor: student seed 3 then distils from teacher
   seed 1, and results report the teacher count beside the spread. Teacher-axis claims are then
   descriptive only, and the paper states why: complete separation at 2 vs 2 is p = 1/6, and the
   reused teacher means the spread does not fully cover teacher variance.

**Never cut:** the shift evaluation · the INT8 comparison · the `full_int8` variant.

---

## 17. STOP AND ASK

Halt and raise with Kaustav. Do not work around these.

- Gate 1 fails twice
- Teachers A and B indistinguishable after a full objective sweep
- Evidence collapse persists after both annealing and λ_kd loop-backs
- Any §5 locked value would need to change
- The §5.2 *training* subsample decision at P2 — **the agent must not pick this alone**
  (the *download* frame is decided: `train_quality` parts 0–1, §5.2)
- A reference figure in §21 does not reproduce from its cited source
- **Any result that looks too good.** A large ECE improvement at no accuracy cost is more
  likely a leak between train and eval than a finding.
- τ or λ_kd would need tuning per cell (they are fixed across all four, §14 P2)

**Decision authority (DECISIONS.md 2026-10-29 roadmap amendments).** Conventions that do not change what is measured —
metric forms, tie-breaks, formatting, tooling — the agent decides, writes the ADR and flags
it in its summary, without stopping. Stop and ask only for the items above or anything that
changes the research question.

**Infrastructure freeze.** No new harness, schema or test-tooling features unless the next
training run needs them.

---

## 18. RISK REGISTER

| Risk | Likelihood | Mitigation |
| --- | --- | --- |
| Silent data-pipeline bug surfacing at P5 | **High — top risk** | Gate 0 arithmetic checks, hashed manifest, `batch_s42.npz`, Gate 1 anchored on a published number |
| Scope creep (extra architectures, extra datasets) | High | §5 locked; `IDEAS.md` absorbs; ADR required |
| INT8 destroys calibration | Medium | QAT fallback; both variants reported either way — this is Table 2, not a failure |
| Evidential loss unstable on binary task | Medium | ReLU evidence, annealed KL, tested reference implementation |
| Seed variance masks the effect | Medium | ≥3 seeds from the start; cut cells before seeds |
| Teacher B indistinguishable from A | Medium | §15 Gate 2 sweep; stop-and-ask if it persists |
| 8 GB VRAM limits teacher | Low | Gradient accumulation; ResNet-50 capped |
| Negative result | Low risk, not a failure | §19.4 — the measurement is the contribution |

---

## 19. REVIEWER Q&A — have these written before you need them

**19.1 "What's novel?"** The measurement, not the method. TinyML reports accuracy after
compression; this traces calibration through distillation, quantization and shift together.
Frame it as a gap, not an invention.

**19.2 "Your teachers are softmax models — what calibration is being transferred?"** See
§9.5. Sharpness profile of the probabilities, not an uncertainty representation.

**19.3 "Why not temperature scaling?"** One global scalar fitted on clean validation data;
it cannot adapt to inputs unlike that data, which is the regime under test. Implemented as a
baseline.

**19.4 "What if calibration doesn't transfer?"** Still a result. Say *which stage* destroyed
it — the ablation grid isolates cause, so the answer is specific, not just "it degraded."

**19.5 "Isn't the classifier just off-the-shelf?"** Deliberately. The classifier is a fixed
reproducible reference so that any measured difference is attributable to the teacher
objective, the output head, or quantization — not to architecture search.

---

## 20. REFUSAL LIST — claims this project never makes

- Never claim the method "improves accuracy." It is not an accuracy contribution.
- Never claim a novel architecture.
- Never claim "well-calibrated" without naming the binning scheme and the seed spread.
- Never report a pooled cross-axis shift delta (§12.4.1).
- Never state a metric that did not come from `results/*.json` (§12.7).
- Never describe `boundary_int8` results as the deployed artifact's calibration without
  stating the decoupling (§11.2).
- Never cite a number from memory. §21 or the source, nothing else.

---

## 21. RESOLVED REFERENCE VALUES — verified 2026-10-28

Quotable as **published reference values**. The agent uses these and does not re-derive them
from memory. **Where the frozen manifest differs, measurement supersedes:** the operative
count is the one measured from `manifests/splits_v1.json`, and the published value stays here
as the reference. Known divergences: Table 5 distance and depiction counts
(`docs/DECISIONS.md`, "Subgroup counts: measured manifest supersedes paper Table 5"); the
Hugging Face `train_quality` size (DECISIONS.md "CORRECTION").

**Wake Vision splits** (TFDS catalog; Wake Vision paper Table 2)

| Split | Examples | Label error |
| --- | --- | --- |
| `train_large` | 5,760,428 | 15.2% |
| `train_quality` | 1,248,230 | 6.8% |
| `validation` | 18,582 | 2.2% |
| `test` | 55,763 | 2.2% |

**Fine-grained subgroup counts** (Wake Vision paper, **Table 5**)

| Axis | Subgroup | Val | Test |
| --- | --- | --- | --- |
| Gender | Female / Male / Unknown | 684 / 1,310 / 1,612 | 2,157 / 3,918 / 4,940 |
| Age | Young / Middle / **Older** / Unknown | 275 / 2,133 / **90** / 1,299 | 884 / 6,595 / **276** / 3,837 |
| Distance | Near / Medium / Far | 5,457 / 2,213 / 398 | 16,333 / 6,876 / 1,140 |
| Lighting | Dark / Normal / Bright | 3,255 / 14,315 / 1,012 | 9,420 / 43,010 / 3,332 |
| Depictions | Person / Non-person / None | 356 / 352 / 8,583 | 978 / 1,101 / 25,802 |

Restricted-metric slices (§12.4.3): **frozen 2026-10-29 before any model ran** (DECISIONS.md,
user decisions) — **Age: Older**, **Age: Young**, **Depiction: Person**. Depiction: Person
measures just above the round ~1,000 cutoff and stays restricted by decision. The test
split's one unlabelled record is excluded at evaluation time: test N = 55,762.

**MLPerf Tiny VWW reference** (MLPerf Tiny paper, Table 1)

| Item | Value |
| --- | --- |
| Reference model | MobileNetV1 ×0.25, 96×96×3, 2 classes |
| TFLite size | 325 KB (v0.5) |
| Quality target | 80.0% Top-1, closed division |
| Reference achieves | ~86% — **not on minival, not an anchor** (see note) |

Sources: Wake Vision arXiv:2405.00892 · TFDS `wake_vision` catalog · MLPerf Tiny
arXiv:2106.07597.

**Note (2026-10-29).** The MLPerf reference trains on the Silicon Labs `vw_coco2014_96` set
(all of COCO2014 train + val; person bbox > 2.5%, sub-threshold images dropped) and reports
accuracy on a random 10% holdout of it. That is a different test set, training set and
labelling rule from VWW minival, so it is a sanity band only, never a Gate 1 target
(DECISIONS.md 2026-10-29, Gate 1 anchor).

**Do not use:** a "83.5–85.4%" V1 ×0.25 band · a 293.8 KB model size · any V1 ×0.25 result
on Wake Vision. The circulating 84.9% / 88.6% figures are **MobileNetV2 ×0.25** (§2.3).

---

## 22. SKILLS — when to invoke what

Load the skill **before** the work, not after. Say which one and why. A skill recalled from
memory is not the skill.

| Phase | Skill | When |
| --- | --- | --- |
| Every task | TDD | Step 2 of §1. Not optional, not conditional. |
| P0, P1 | `engineering:testing-strategy` | Designing the §13 matrix |
| On 2nd repair failure | `engineering:debug` | Before attempting the 3rd cycle (§1 step 6) |
| Phase end | `engineering:code-review` | Phase end only. Running it per task spends the §1.2 budget and finds nothing more. |
| P5, P6 | `data:data-visualization` | Reliability diagrams, risk–coverage plots |
| P4–P6 | `engineering:documentation` | Paper sections, dataset card |

**Do not refactor, restructure, or tidy outside the current task.** If it needs doing it is
the next task and it goes in `docs/STATE.md`. An unprompted refactor is scope creep that
arrives already committed.

Skills named here may not be installed. Use the nearest installed equivalent and record the
substitution in `docs/STATE.md`.

---

## 23. DEFINITION OF DONE

- [ ] `make ci` exits 0 on `main`
- [ ] Every phase tagged `phase-N-green`
- [ ] `results/` holds one JSON per (cell, seed, precision, rep) with commit SHAs
- [ ] Tables 1, 2, 3 generated by `scripts/collect_results.py`, zero hand-typed metrics
- [ ] Every delta carries a seed spread or an explicit inconclusive label
- [ ] Conclusions verified under ≥2 binning schemes
- [ ] `full_int8` reported alongside `boundary_int8`
- [ ] §9.5 framing sentence present in the paper
- [ ] `docs/DECISIONS.md` has an entry for every locked-value change
- [ ] A reviewer could rerun any single reported number from a config and a seed

---

## 24. THE ONE THING TO REMEMBER

The deployed INT8 artifact is the unit of analysis, and the contribution is a measurement.
Every shortcut that makes a number look better — floating the head, selecting the teacher on
accuracy, one seed, one binning scheme, dropping the thin subgroup — quietly changes the
question being answered into one nobody asked. Measure the thing you said you would measure,
and report what it says.
