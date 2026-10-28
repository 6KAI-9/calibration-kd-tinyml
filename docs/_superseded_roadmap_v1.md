# PROJECT ROADMAP — Calibration-Aware Knowledge Distillation for Uncertainty-Aware Person Detection on Microcontrollers

**Owner:** Kaustav Chakraborty (24BCE7822) · VIT-AP · DL course project + research paper
**Status:** Loop 0 not started · Created 2026-10-28 · Reference values verified 2026-10-28 (§10)
**This document is binding.** Any agent working on this repository reads this file first and follows it exactly.

---

## 0. RULES FOR THE AGENT

These are not suggestions. Violating any of them invalidates experimental results.

1. **Read this file at the start of every session.** Re-read the current Loop's section before writing code.
2. **Never skip a gate.** A Loop is not complete until its gate passes. If a gate fails, execute the loop-back for that gate — do not proceed to the next Loop "temporarily."
3. **Never touch sealed splits.** The shift evaluation splits are sealed until Loop 4. The data loader must raise `RuntimeError` if a sealed split is requested from `train.py` or `sweep.py`. Do not add a bypass flag.
4. **Never change a locked value silently.** Locked values live in `configs/` and `manifests/`. Changing one requires a `DECISIONS.md` entry stating what changed, why, and which results are invalidated.
5. **Report gates as pass/fail only.** Do not print the full verification checklist to the console or to chat. Print the gate name, PASS or FAIL, and on failure the single triggering value. The checklist lives in this file; the output does not repeat it.
6. **Do not report errors in existing code unless asked.** Fix them and move on, or raise them if they block a gate.
7. **Stop and ask** under the conditions in §9. Do not guess past them.
8. **Do not add scope.** No extra architectures, no extra datasets, no extra metrics beyond §6. If something seems worth adding, write it to `IDEAS.md` and continue.
9. **Every experiment is config-driven.** No hardcoded hyperparameters in training scripts. No manual one-off runs that produce reported numbers.
10. **Every result artifact is reproducible from a config + a seed.** If it isn't, it does not go in the paper.

---

## 1. WHAT THIS PROJECT CLAIMS

**Research question.** Does a teacher's calibration quality survive distillation into a tiny, quantized student with a single-pass evidential head — and does it hold under deployment shift?

**Unit of analysis: the deployed INT8 artifact.** Not the FP32 model. Every headline claim is about something that could run on a microcontroller.

**The contribution is a measurement, not a method.** The TinyML literature reports accuracy after compression, not calibration. Nobody has traced calibration through distillation *and* quantization *and* shift together. Do not oversell this as a novel architecture in the paper or in any generated text.

**What is NOT claimed:** that the evidential head improves accuracy; that this beats deep ensembles on quality; that the method is novel.

---

## 2. INVARIANTS

Fixed for the whole project. Changing any of these is a §9 stop-and-ask.

| Invariant | Value |
| --- | --- |
| Framework | TensorFlow / Keras, end to end. No PyTorch, no ONNX, no ExecuTorch. |
| Student architecture | MobileNetV1, width multiplier 0.25, input 96×96×3 |
| Teacher architecture | ResNet-50, ImageNet-pretrained, input 224×224 |
| Task | Binary single-label classification, person / no-person |
| Training data | **Wake Vision `train_quality`** (1,248,230 images, 6.8% label error). **Never `train_large`** (5,760,428 images, 15.2% label error). See §2.3. |
| Primary evaluation | Wake Vision `test` (55,763) |
| Anchor evaluation | VWW test set — the only split with a published MobileNetV1 ×0.25 reference. Gate 1 is defined against this. |
| Shift evaluation | Wake Vision `test` subgroup slices, sealed until Loop 4 |
| Rep-dataset source | Wake Vision `validation` subgroup slices (18,582 total). Never `test`. |
| Evidence activation | **ReLU**. Not softplus, not exp. |
| Quantization | TFLite post-training INT8. QAT only if Gate 1 fails twice. |
| Experiment grid | teacher objective {CE, calibration-aware} × student head {softmax, evidential}. **All four cells are distilled.** There is no non-KD arm. |
| Seeds | ≥3 per cell, 5 preferred. All reported numbers are mean ± std. |

### 2.1 The grid, stated unambiguously

| Cell | Teacher | Student head | Purpose |
| --- | --- | --- | --- |
| C1 | Standard CE | Softmax | Reference |
| C2 | Standard CE | Evidential | Isolates the head |
| C3 | Calibration-aware | Softmax | Isolates the teacher |
| C4 | Calibration-aware | Evidential | Proposed |

Each cell × {FP32, INT8-full-head, INT8-boundary-head} × {clean, shift} × seeds.

### 2.2 The INT8 head decision — read this carefully

A full-INT8 evidential head (evidence → α → α/S all inside the quantized graph) may lose calibration through fixed-point division and activation lookup noise. The standard engineering fix is to terminate the quantized graph at the ReLU evidence output and do the α/S arithmetic in float32 on the host.

**Both variants are built and measured. The boundary variant is not a silent fix.**

- `full_int8` — whole head quantized. This is the honest deployed artifact.
- `boundary_int8` — graph terminates at evidence; α/S computed in float32 after dequantization.

The gap between them is a reportable engineering finding
 ("naively quantizing an evidential head costs X ECE; decoupling at the logit boundary recovers it"). If the project only reported the boundary variant, it would be answering a different question than §1 states. Do not let a later optimization quietly drop `full_int8`.

### 2.3 Why Wake Vision, not VWW — and the one decision still open

Training moved from VWW to Wake Vision `train_quality` on 2026-10-28. Reason: `train_large` carries 15.2% label error and `train_quality` 6.8%. Label noise corrupts a *calibration* measurement far more severely than an accuracy measurement, because the Dirichlet KL regulariser spends capacity fighting wrong ground truth. This project measures calibration, so the noisy split is disqualified regardless of what it does to accuracy.

Consequence: **there is no published MobileNetV1 ×0.25 number on Wake Vision.** The Wake Vision paper benchmarks MobileNetV**2** ×0.25 (84.9% WV test / 88.6% VWW test). The only published V1 ×0.25 anchor is MLPerf Tiny's ~86% on the VWW test set. Therefore Gate 1 is defined on the **VWW test set**, and the Wake Vision test number is recorded but not gated on the first run — you would be the first to measure that configuration.

**OPEN DECISION — subsampling.** 1.25M images at 224×224 through ResNet-50 is a one-time teacher-logit caching cost, but it is not small on 8 GB. A deterministic stratified subsample of `train_quality` makes the budget comfortable and breaks comparability with the published numbers you just anchored to. Pick one, write it into `DECISIONS.md` with the subsample seed and size before Loop 2. Do not let an agent decide this silently.

### 2.4 Reporting rules forced by the subgroup structure

The fine-grained axes slice different populations — lighting partitions the entire validation set (3,255 + 14,315 + 1,012 = 18,582), depictions sum to 9,291 (the person half), gender and age sum to neither.

1. **Compute shift deltas per axis. Never pool across axes.** Pooling averages over different denominators.
2. **Print N in every table header.**
3. **No 15-bin equal-width ECE on any slice below ~1,000 test samples.** This excludes Age: Older (N_test = 276) outright and puts Age: Young (N_test = 884) on notice. Those slices get Brier, NLL, and 10-bin adaptive (equal-mass) ECE only.

---

## 3. REPOSITORY LAYOUT

Fresh repository. **Do not reuse or rename `3d-brain-tumor-segmentation-uncertainty`** — that repo belongs to a dropped topic and its history will read as a different project to a reviewer.

```
calibration-kd-tinyml/
├── ROADMAP.md                  # this file
├── DECISIONS.md                # every locked-value change, dated
├── IDEAS.md                    # out-of-scope ideas, not acted on
├── configs/
│   ├── experiment_schema.yaml  # schema + manifest SHA-256
│   ├── base.yaml
│   ├── teacher_a.yaml
│   ├── teacher_b.yaml
│   └── cells/{c1,c2,c3,c4}.yaml
├── manifests/
│   └── splits_v1.json          # file paths, labels, subgroup tags
├── src/
│   ├── data/      # loader, augmentation, sealing guard
│   ├── models/    # student, teachers, evidential head
│   ├── losses/    # ce, focal, label_smoothing, edl, kd
│   ├── quant/     # tflite export, both head variants, rep datasets
│   ├── metrics/   # ece, adaptive_ece, nll, brier, risk_coverage
│   └── train.py / sweep.py / evaluate.py
├── scripts/
│   ├── build_manifest.py
│   ├── audit_subgroups.py
│   └── test_tflite_ops.py
├── artifacts/     # .keras and .tflite, gitignored
├── results/       # json per run, committed
└── paper/
```

### 3.1 Artifact naming

```
{cell}_{seed}_{precision}_{rep}.{ext}
c4_s1_fp32.keras
c4_s1_full_int8_cleanrep.tflite
c4_s1_boundary_int8_cleanrep.tflite
c4_s1_boundary_int8_shiftrep.tflite
```

Every result JSON records: cell, seed, precision, rep-dataset source, manifest SHA, git commit, timestamp.

---

## 4. CONFIG SCHEMA

Every key present from Loop 0, even where unused. Retrofitting this in Loop 3 is how reproducibility dies.

```yaml
run:
  cell: c4
  seed: 1
  manifest_sha256: "<locked in Loop 0>"
data:
  train_split: wake_vision_train_quality
  val_split: wake_vision_validation
  anchor_eval: vww_test          # Gate 1 is defined on this
  primary_eval: wake_vision_test
  subsample: null                # or {size: N, seed: K} — see §2.3 open decision
  sealed_splits: [wv_test, wv_test_lighting, wv_test_distance,
                  wv_test_depiction, wv_test_gender, wv_test_age]
  student_res: 96
  teacher_res: 224
  normalization: "[-1,1]"
model:
  student: mobilenet_v1_025
  head: evidential          # softmax | evidential
  evidence_activation: relu
teacher:
  checkpoint: artifacts/teacher_b.keras
  objective: focal           # ce | focal | label_smoothing
  focal_gamma: 2.0
  label_smoothing: 0.05
kd:
  enabled: true
  target: expected_probability   # see §7.2
  temperature: 4.0
  lambda_kd: 0.5
edl:
  beta_max: 0.2
  kl_warmup_epochs: 5
  kl_ramp_epochs: 15
quant:
  variants: [full_int8, boundary_int8]
  rep_dataset: clean          # clean | shift_mixed
  rep_samples: 300
```

---

## 5. LOOP TOPOLOGY

```
LOOP 0  Scaffolding, split lock, op-support test
   │
   ▼
LOOP 1  FP32 + INT8 baseline  ◄── Gate 1 fail → data loader / rep dataset
   │
   ▼
LOOP 2  Teachers + softmax KD ◄── Gate 2 fail → teacher objective sweep
   │
   ▼
LOOP 3  Evidential head + metrics ◄── Gate 3 fail → KL annealing / λ_kd
   │
   ▼
LOOP 4  Grid × seeds × quant variants × shift eval
   │
   ▼
BUFFER  Plots, paper, camera-ready
```

---

## 6. LOOPS IN DETAIL

### LOOP 0 — Scaffolding and verification · Days 1–3 (28–30 Oct)

**Build**

1. Fresh repo, TF/Keras, deterministic seeding (`tf.keras.utils.set_random_seed`, `tf.config.experimental.enable_op_determinism`).
2. Q1–Q3 are **resolved** (§10). The only remaining decision is the §2.3 subsample question. Copy the resolved values into `DECISIONS.md` with sources.
3. `scripts/build_manifest.py` → `manifests/splits_v1.json`: exact relative paths, labels, subgroup tags. SHA-256 it; hardcode the hash in `configs/experiment_schema.yaml`.
4. Sealing guard: data loader raises `RuntimeError` if a `sealed_splits` entry is requested from `train.py` or `sweep.py`.
5. `scripts/audit_subgroups.py` → per-subgroup sample counts.
6. `scripts/test_tflite_ops.py` on an **untrained** MobileNetV1 ×0.25 with both head variants attached.

**Gate 0**

| Check | Pass condition |
| --- | --- |
| Manifest integrity | `shasum -a 256` matches the value in the config schema |
| Sealing | Requesting a sealed split from `train.py` raises |
| Op support | Both head variants convert to pure INT8 with zero `SELECT_TF_OPS` fallbacks |
| Subgroup viability | Audit reproduces the published counts in §10 Q2. Any slice below 1,000 test samples is flagged for restricted metrics per §2.4.3 |
| Split arithmetic | Lighting slices sum to 18,582 (full validation). If they don't, the manifest builder is wrong. |

**Note on the op-support test.** An untrained model answers *op support only*. It cannot tell you anything reliable about dynamic ranges, because random weights produce unrepresentative logit distributions. The range question is asked in Loop 3 with trained weights. Do not conflate these.

**Loop-back**

- Division falls back to float in `full_int8` → try `RECIPROCAL` + `MULTIPLY`; if still failing, record in `DECISIONS.md` that `full_int8` is partially-float and say so in the paper. Do not drop the variant.
- Counts don't match §10 Q2 → the manifest builder is reading the wrong split or dropping records. Fix before anything else; every downstream number depends on it.
- Age: Older is already known-thin (276 test / 90 val). It is **not** dropped — it is reported under the restricted metric set in §2.4.3 with N printed. Dropping the only older-adult slice from a fairness axis is worse than reporting it with honest error bars.

---

### LOOP 1 — Baseline · Weeks 1–3 (31 Oct – 20 Nov)

**This is the gate the whole project rests on. Nothing novel starts until it passes.**

**Week 1 — data pipeline**
`tf.data` reading strictly from the locked manifest. 96×96 student, 224×224 teacher. Random horizontal flip + random resized crop. Dump one augmented batch at seed 42 and verify pixel range is `[-1,1]`.

**Week 2 — FP32 student**
MobileNetV1 ×0.25, standard cross-entropy, no KD, to convergence on Wake Vision `train_quality`.

**Week 3 — INT8 PTQ**
PTQ with 300 clean validation samples as representative dataset. Measure `.tflite` flatbuffer size in KB and arena size via the TFLite Micro interpreter. Evaluate on **both** VWW test and Wake Vision test.

**Gate 1** — defined on the VWW test set, the only split with a published MobileNetV1 ×0.25 reference.

| Check | Pass condition |
| --- | --- |
| Hard floor | FP32 VWW test ≥ **80.0%** — the MLPerf Tiny closed-division quality target. Below this the pipeline is broken, not underperforming. |
| Expected band | FP32 VWW test ≥ **84%**, with ~86% expected (the MLPerf Tiny reference figure) |
| INT8 accuracy drop | < 1.5% absolute vs FP32 |
| Model size | ≤ **325 KB** (MLPerf Tiny v0.5 reference TFLite size) |
| Wake Vision test | **Recorded, not gated.** No published V1 ×0.25 number exists for this split. Log it; do not fail on it. |

**Loop-back** — almost every failure here is one of three things, in order of likelihood:

1. Person-area threshold mismatch between the Wake Vision and VWW labelling rules — these are different datasets with different conventions, and you are now training on one and anchoring on the other.
2. Representative dataset fed `[0,255]` uint8 where the model expects `[-1,1]` float32.
3. RGB/BGR channel order.

Fix and re-run Week 2–3. **If Gate 1 fails twice, stop and ask (§9).**

---

### LOOP 2 — Teachers and softmax KD · Weeks 4–6 (21 Nov – 11 Dec)

**Week 4 — Teacher A.** ResNet-50, ImageNet-pretrained, 224×224, standard cross-entropy. Gradient accumulation to reach effective batch ≥128 on 8 GB VRAM.

**Week 5 — Teacher B.** Identical architecture, focal loss (γ=2.0) or label smoothing (ε=0.05).
**Checkpoint selection rule: lowest validation adaptive-ECE, subject to accuracy within 1.0% of Teacher A.** Selecting on accuracy here destroys the horizontal axis of the grid. This is the single easiest mistake to make in this project by habit.

**Week 6 — KD pipeline.**
Pre-compute and cache both teachers' logits over the training set to TFRecord. The 224×224 teacher forward pass then never runs again, which is what makes the Loop 4 seed sweep affordable.
Sweep τ ∈ {2,4} and λ_kd ∈ {0.5,0.7} on clean validation for C1 and C3 only.

**Gate 2**

| Check | Pass condition |
| --- | --- |
| Teacher separation | Teacher B adaptive-ECE lower than Teacher A by ≥1.5 points, accuracy within 1.0% |
| KD works | C1 and C3 students train and beat the Loop 1 baseline |
| Cache integrity | Cached logits reproduce a live teacher forward pass on a 100-sample spot check |

**Loop-back** — Teacher B not better calibrated: sweep γ ∈ {1,2,3} or ε ∈ {0.05,0.1}, re-select strictly on ECE, re-cache. If after a full sweep the two teachers are indistinguishable, that is a §9 stop-and-ask — the experiment's horizontal axis is gone and the design needs revisiting, not a workaround.

---

### LOOP 3 — Evidential head and metrics · Weeks 7–8 (12–25 Dec)

**Week 7 — evidential head.**

Loss, locked:

```
L = (1 - λ_kd) · L_EDL(α, y)
  + λ_kd · τ² · KL( teacher_softmax(z_T/τ) ‖ p̂ )
  + β_t · KL( Dir(α̃) ‖ Dir(1,1) )
```

where `p̂ = α/S` is the Dirichlet expected probability, `S = Σα`, and `β_t` follows the warmup/ramp in the config.

**§7.2 — why the KD term targets `p̂`.** Three formulations were considered. Feature-level distillation (matching the penultimate embedding, letting the EDL loss own the output layer) was **rejected**: it severs the output distribution from the transfer path, and the output distribution is exactly where calibration lives. Distilling onto `p̂` keeps the calibration signal on the path under study. Do not substitute feature-level KD as a stability fix without a `DECISIONS.md` entry — it changes what the project measures.

Start from a tested EDL reference implementation. Do not write the loss from the paper unassisted; the binary case (a Beta distribution) is known to be unstable.

Log every epoch on clean validation: (1) accuracy, (2) mean total evidence S̄ on **correct** predictions, (3) mean S̄ on **incorrect** predictions.

**Week 8 — metrics engine + trained range diagnostic.**

Metrics module: equal-width ECE at 10/15/20 bins, adaptive equal-mass ECE at 15 bins, NLL, Brier, risk–coverage with AURC. Baselines: temperature scaling, MC-Dropout.

**Multiple binning schemes are mandatory, not optional.** ECE is a biased, high-variance estimator and a single binning choice is not a defensible basis for a headline claim.

Trained quantization diagnostic: export one trained evidential student as both `full_int8` and `boundary_int8`, measure ΔECE on clean validation. This is where the dynamic-range question from Loop 0 actually gets answered.

**Gate 3**

| Check | Pass condition |
| --- | --- |
| No evidence collapse | S̄ on correct predictions meaningfully above S̄ on incorrect; not S̄ ≈ 2 everywhere |
| Uncertainty is useful | AURC improves over the C1 softmax baseline |
| Quant diagnostic logged | ΔECE between head variants recorded in `results/` |

**Loop-back** — evidence collapse (S̄ ≈ 2 across all samples) means the KL regularizer came in too hard: β_t = 0 for 5 epochs, then linear ramp to 0.2 over 15. If KD and EDL fight (accuracy fine, evidence degenerate), sweep λ_kd ∈ {0.3,0.5,0.7}. Do not fix this by switching to feature-level KD.

---

### LOOP 4 — Grid, shift unseal, paper · Weeks 9–10 (26 Dec – 8 Jan)

**Week 9 — multi-seed grid.** 4 cells × 3–5 seeds = 12–20 student runs. Cached teacher logits make these cheap.

For every checkpoint, export automatically:
1. `full_int8_cleanrep`
2. `boundary_int8_cleanrep`
3. `boundary_int8_shiftrep` — 300 images drawn from the Wake Vision **validation** subgroup slices (`dark`, `bright`, `far`, `person_depiction`), never from `test`. Record those indices and **exclude them from clean-validation metrics** so the rep-dataset ablation isn't scored on its own calibration set.

**The rep-dataset ablation is not optional.** INT8 ranges calibrated on clean data are tuned to clean inputs, which is itself a candidate cause of degradation under shift — a confound sitting directly under the headline result. Measuring it turns the confound into a second finding.

**Parallel track:** write paper Sections 1–3 while the sweep runs. Writing does not start in Week 11.

**Week 10 — unseal and compute.** Unseal the shift splits. Run evaluation once across all FP32 and INT8 artifacts. Produce:

- **Table 1** — the 2×2 grid, FP32 vs INT8, clean vs shift, mean ± std, **per axis, N in every header**
- **Table 2** — `full_int8` vs `boundary_int8` (the engineering finding)
- **Table 3** — clean-rep vs shift-mixed-rep PTQ (the confound ablation)

**Gate 4**

| Check | Pass condition |
| --- | --- |
| Statistical validity | Every reported delta exceeds seed std, or is explicitly reported as inconclusive |
| Binning robustness | Conclusions hold across at least two binning schemes |
| Completeness | All three tables populated |

**Loop-back** — if seed variance masks the ECE deltas, cut secondary ablations and run 2 more seeds on the core cells. **Cut cells before cutting seeds.** A two-cell comparison with error bars is publishable; an eight-cell grid without them is not.

---

### BUFFER — Weeks 11–12 (9–22 Jan)

Reliability diagrams and risk–coverage curves with ±1 std bands. Discussion and limitations. Explicitly state the softmax-teacher framing (§8.1).

---

## 7. CUT ORDER

When time runs short, cut strictly in this order. Do not improvise a different order.

1. Interactive web demo — **cut first, it is not a paper dependency**
2. Secondary τ / λ ablations
3. Demographic sub-axis (if Loop 0 flagged it thin)
4. Grid cells C2 and C3, collapsing to C1 vs C4
5. Seeds — **last resort, below 3 the paper has no claim**

**Never cut:** the shift evaluation, the INT8 comparison, or the `full_int8` variant.

---

## 8. THINGS A REVIEWER WILL ASK — have the answer written

**8.1 "Your teachers are softmax models. What calibration is being transferred?"**
A softmax teacher has no evidence to transfer, only a probability vector. "Calibration transfer" here means transferring the *sharpness profile* of the teacher's probabilities, not its uncertainty representation. Write this sentence into the paper's formulation section; do not improvise it in a review.

**8.2 "What's novel?"**
The measurement, not the method. TinyML reports accuracy after compression; this traces calibration through distillation, quantization and shift together. Frame it as a gap, not an invention.

**8.3 "Why not temperature scaling?"**
One global scalar fitted on clean validation data. It cannot adapt to inputs unlike that data, which is precisely the regime being tested. It is implemented as a baseline, not dismissed.

**8.4 "What if calibration doesn't transfer?"**
Still a result. The contribution is the measurement. A negative finding with clean isolation is publishable; say which stage destroyed calibration, not merely that it degraded.

---

## 9. STOP AND ASK

Halt and raise with Kaustav. Do not work around these.

- Gate 1 fails twice
- Teachers A and B indistinguishable after a full objective sweep (Gate 2 structural failure)
- Evidence collapse persists after both annealing and λ_kd loop-backs
- Any invariant in §2 would need to change
- The §2.3 subsample decision — agent must not pick this alone
- Any reference figure in §10 turns out not to reproduce from the cited source
- A deadline change compresses runway below the cut order's capacity
- Any result that looks too good — a large ECE improvement with no accuracy cost is more likely a leak between train and eval splits than a finding

---

## 10. RESOLVED REFERENCE VALUES — verified 2026-10-28

Verified against primary sources. Figures below are quotable; the agent uses these and does not re-derive them from memory.

**Q1 — Wake Vision splits** (TFDS catalog + Wake Vision paper, Table 2)

| Split | Examples | Label error |
| --- | --- | --- |
| `train_large` | 5,760,428 | 15.2% — **banned** |
| `train_quality` | 1,248,230 | 6.8% — **use this** |
| `validation` | 18,582 | 2.2% |
| `test` | 55,763 | 2.2% |

**Q2 — fine-grained subgroup counts** (Wake Vision paper, **Table 5**)

| Axis | Subgroup | Val | Test |
| --- | --- | --- | --- |
| Gender | Female / Male / Unknown | 684 / 1,310 / 1,612 | 2,157 / 3,918 / 4,940 |
| Age | Young / Middle / **Older** / Unknown | 275 / 2,133 / **90** / 1,299 | 884 / 6,595 / **276** / 3,837 |
| Distance | Near / Medium / Far | 5,457 / 2,213 / 398 | 16,333 / 6,876 / 1,140 |
| Lighting | Dark / Normal / Bright | 3,255 / 14,315 / 1,012 | 9,420 / 43,010 / 3,332 |
| Depictions | Person / Non-person / None | 356 / 352 / 8,583 | 978 / 1,101 / 25,802 |

Restricted-metric slices per §2.4.3: **Age: Older** (276), **Age: Young** (884).

**Q3 — MLPerf Tiny VWW reference** (MLPerf Tiny paper, Table 1)

| Item | Value |
| --- | --- |
| Reference model | MobileNetV1 ×0.25, 96×96×3, 2 classes |
| TFLite model size | 325 KB (v0.5) |
| Quality target | 80.0% Top-1, closed division |
| Reference model achieves | ~86% |

Sources: Wake Vision arXiv:2405.00892 · TFDS `wake_vision` catalog · MLPerf Tiny arXiv:2106.07597.

**Values that did NOT verify and must not be used:** a "83.5–85.4%" MobileNetV1 ×0.25 band; a 293.8 KB model size; any MobileNetV1 ×0.25 result on Wake Vision. The widely-quoted 84.9% / 88.6% figures are **MobileNetV2 ×0.25**, a different architecture from this project's student.

---

## 11. PROGRESS LOG

The agent appends one line per completed gate. Nothing else.

```
[date] GATE 0 — PASS/FAIL
[date] GATE 1 — PASS/FAIL
[date] GATE 2 — PASS/FAIL
[date] GATE 3 — PASS/FAIL
[date] GATE 4 — PASS/FAIL
```
