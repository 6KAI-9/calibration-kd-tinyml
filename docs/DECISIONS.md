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
