# DECISIONS

Every change to a locked value in ROADMAP.md §5 gets an entry here: what changed, why,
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

See ROADMAP.md §21. Split counts, subgroup counts (Table 5) and the MLPerf Tiny
VWW row (Table 1) all reproduce from source.

Rejected as unverifiable: a "83.5-85.4%" MobileNetV1 x0.25 band; a 293.8 KB model
size. The 84.9% / 88.6% figures in circulation are MobileNetV2 x0.25, a different
architecture from this project's student.

Invalidates: nothing (pre-code).

---

## 2026-10-28 — RESOLVED: §5.2 splits into two decisions (supersedes the OPEN entry)

The original entry treated "subsample `train_quality`" as one decision. It is two, with
different reversibility, and conflating them was a mistake in the roadmap.

**Download decision — irreversible at current bandwidth. DECIDED: no subsample.**
Pull all 30 `train_quality` parquet shards. Redownloading because the subsample was too
aggressive costs another overnight run at ~0.9 MB/s; keeping the full set on local disk
costs ~42 GiB of a 955 GiB ext4 volume. Disk is cheap here, bandwidth is not.

**Training decision — freely reversible from a complete local copy. DEFERRED to P2.**
`subsample: null` stays in the config. If teacher-logit caching proves too slow on the
RTX 4060, subsample in the loader at P2 and record size and seed here then. The
comparability argument against the published anchor stays available either way.

Decided by the user, 2026-10-28. Invalidates: nothing (pre-code).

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

---

## 2026-10-28 — Dataset acquisition moves from TFDS to Hugging Face parquet shards

TFDS lists `wake_vision` at **239.25 GiB** dataset size, which covers all four splits
including the banned 5.76M-image `train_large`. This project needs ~19% of that:
`train_quality` (~42 GiB) plus `validation` and `test` (~2.5 GiB). Measured WSL throughput
is ~0.9 MB/s, so the full archive is ~3.1 days of continuous download against ~14 hours for
what is actually used.

`Harvard-Edge/Wake-Vision` on Hugging Face exposes the splits as independently addressable
parquet shards (`data/train_quality_part_0-000NN-of-00030.parquet`), so `train_quality` can
be fetched without `train_large`. Shard-level granularity also means a dropped connection
costs one shard rather than a restart — material at this bandwidth.

§5's locked dataset is unchanged. Only the acquisition path changes, and with it the layout
`build_manifest.py` reads. Record the exact shard list and checksums in
`manifests/splits_v1.json` provenance so the manifest hash remains verifiable.

Source: TFDS wake_vision catalog; Harvard-Edge/Wake-Vision on Hugging Face.
Invalidates: nothing (pre-code). Blocks: task 0.7, which must not assume a TFDS layout.

---

## 2026-10-28 — P0 reordered so the download is not on the critical path

Nothing remaining in P0 needs `train_quality`. The subgroup audit, split-arithmetic test,
sealing guard, manifest builder and untrained converter test all run against `validation`
and `test` — ~2.5 GiB, roughly 45 minutes at measured throughput.

Order: fetch `validation` + `test` first, complete tasks 0.7–0.14 and tag `phase-0-green`,
with the 30 `train_quality` shards downloading in the background throughout. The
alternative idles the build for ~14 hours on data P0 never reads.

Invalidates: nothing (pre-code).

---

## 2026-10-28 — Determinism verification is incomplete until P1

`scripts/verify_determinism.py` (task 0.4, green) trains a MobileNet-style block twice at
one seed and compares weights byte for byte. That covers GPU kernel determinism, including
depthwise conv, which was the real risk.

It does not cover the input pipeline, because the input pipeline does not exist yet. The
dominant nondeterminism source in this project is `tf.data` — shuffle buffers, parallel
interleave, and the §6.2 random crop and flip. A seeded model with an unseeded input
pipeline gives a passing test and an irreproducible project.

Gate 0 stands as written. §13.2 already requires byte-identical augmented batches under a
fixed seed; P1 now carries the task that verifies it end to end.

Invalidates: nothing. Scope: adds P1 task 1.3b.

---

## 2026-10-28 — ruff runs with its defaults: 88-character lines

No `[tool.ruff]` section exists and ROADMAP.md does not set a line length, so `ruff format`
uses its default of 88. Recorded so that it reads as a choice, not an accident; changing it
is a one-line `pyproject.toml` edit plus a repo-wide `ruff format`.

Invalidates: nothing.

---

## 2026-10-28 — §5.2 split into two decisions (user)

Resolves the download half of the OPEN subsampling entry above; the training half stays open.

1. **Download decision — full `train_quality`, no subsample.** Decided by the user.
   Caveat recorded the same day: the Hugging Face mirror chosen for acquisition holds
   1,196,221 `train_quality` examples, not the 1,248,230 in §21 — `part_21` of its 24 parts
   is absent (HTTP 404). Until that is resolved there is no source for "full"; see the
   pending acquisition ADR.
2. **Training decision — deferred to P2.** `configs/experiment_schema.yaml` keeps
   `data.subsample: null`. Size and seed, if any, are recorded here before P2 starts, and the
   agent still does not choose them alone (§17).

Invalidates: nothing (pre-code).

---

## 2026-10-28 — CORRECTION: acquisition figures, download frame, and the link cap

Supersedes the figures (not the reasoning about reversibility) in four entries above:
"RESOLVED: §5.2 splits into two decisions", "Dataset acquisition moves from TFDS to Hugging
Face parquet shards", "P0 reordered so the download is not on the critical path", and
"§5.2 split into two decisions (user)". Those entries assumed `train_quality` was 30 shards
(~42 GiB) and validation + test ~2.5 GiB. Measured against the source, neither holds.

**What `Harvard-Edge/Wake-Vision` actually contains** (README `dataset_info` + repo tree):

| Split | Layout | On disk | Examples |
| --- | --- | --- | --- |
| `validation` | 11 shards | 4.93 GiB | 18,582 (matches §21) |
| `test` | 32 shards | 14.74 GiB | 55,763 (matches §21) |
| `train_quality` | 23 parts × 30 shards | ~320 GiB | 1,196,221 — **not** §21's 1,248,230 |

`train_quality_part_21` is absent (its first shard returns HTTP 404); each part holds 52,010
examples, which accounts for the gap. The full split is therefore not obtainable from this
mirror, and at ~320 GiB it would exceed TFDS's entire 239.25 GiB dataset anyway.

**TFDS is not a fallback.** `tfds.load("wake_vision", split="validation")` does not fetch
prepared files from GCS: it builds from source via `dataverse.harvard.edu` → Dataverse S3
(`dvn-cloud-iqss`), requests `wake_vision_train_large.csv` even for a validation-only load,
and stalled on dropped connections (0 MiB after 54 s).

**Download frame — DECIDED by the user:** `validation` + `test` in full (43 shards,
19.67 GiB) and `train_quality` parts 0–1 (60 shards, 27.89 GiB, **104,020 examples**,
counted from the parquet footers). ~47.6 GiB total, ~7 h at the link cap below. Every shard
is SHA-256-verified against its Hugging Face LFS object id.

**Rationale.** Gate 1 is anchored on VWW, and full `train_quality` was never required by the
gate. VWW draws its training data from a pool of 115k COCO2014 train+val images, holding out
the 8k-image minival for evaluation (Chowdhery et al., arXiv:1906.05721) — the anchor model
trained on the same order of data as this frame. Full `train_quality` adds days of download
for a gate that does not depend on it.

**Consequences.**
- §5's "Training data" row changes from the full split to the frame. §21 keeps the
  published full-split counts; they describe the dataset, not what this project trains on.
- `data.subsample: null` now means *no subsampling within the frame*. The §5.2 training
  decision (subsample further, at P2) stays deferred and still needs the user (§17).
- Parts 0–1 are a contiguous slice of the mirror's ordering, not a drawn sample. Before P1
  trains on them, their person fraction and subgroup-tag rates are checked against
  `validation` to rule out an ordering artefact (STATE task 0.7b).

**Link cap — measured; do not re-litigate.** Throughput is capped at ~1.75–2.0 MB/s on the
link, upstream of both network stacks; parallel downloaders do not raise it. 60 s per run on
the same verified shard, total measured on the Wi-Fi adapter with a background fetch running:

| Method | Link total | Of which the tested tool |
| --- | --- | --- |
| background fetch only | 1.925 MB/s | — |
| curl, 1 connection (Windows) | 1.763 MB/s | ~0.84 MB/s |
| `hf_transfer`, 16 connections (WSL) | 2.038 MB/s | ~1.79 MB/s |
| `aria2c -x16 -s16` (Windows) | 1.747 MB/s | ~1.60 MB/s |

More connections take bandwidth from the concurrent stream instead of adding to the total.
Single-stream WSL vs Windows on an identical file showed no consistent stack difference
(each won one round). Traffic to huggingface.co routes through the Cloudflare WARP
interface; whether WARP or the ISP sets the cap was not tested and is not blocking.

Invalidates: nothing (pre-code; no manifest exists yet).

---

## 2026-10-28 — WSL2 memory capped in `.wslconfig`: 8 GB RAM, 8 GB swap

Part of the reproducible environment, in the same category as `scripts/env.sh`: a run that
depends on how much host RAM the WSL2 VM could take is not tied to a stack.

`C:\Users\chakr\.wslconfig` (host-side; lives outside the repo, so it is recorded here):

```ini
[wsl2]
memory=8GB
swap=8GB
```

Applied with `wsl --shutdown`; inside WSL, `free` then reports 7 GiB RAM (the remainder is
kernel-reserved) and 8 GiB swap.

**Why.** Without a cap, WSL2's VM grows into host memory and does not hand it back promptly.
On 2026-10-28 TensorFlow test runs and the dataset fetch together pushed the host critically
low on memory, and both background downloads were killed. The download itself was only the
trigger. **The real reason for the cap is P2:** ResNet-50 teacher training at 224×224 with
gradient accumulation (§3), plus the teacher-logit cache, is the heaviest host-memory load in
the build. A fixed ceiling makes its batch size and cache chunking reproducible decisions
instead of whatever the host happened to have free.

**Operating rule that goes with it:** TensorFlow work and the dataset fetch never run
concurrently; they are serialised.

Revisit if P2 shows the cap forcing a smaller effective batch than §3 needs, or on new
hardware. A change here is an environment change and gets its own entry.

Invalidates: nothing (no training has run).

---

## 2026-10-28 — Subgroup counts: measured manifest supersedes paper Table 5 (distance, depiction)

**Finding (stop-and-ask, resolved by the user).** On `validation`, three of §21's five axes
reproduce exactly from the Hugging Face shards; two do not.

| Axis | Paper, Table 5 (Val) | Measured, manifest (Val) | Tagged records |
| --- | --- | --- | --- |
| Gender F / M / Unknown | 684 / 1,310 / 1,612 | 684 / 1,310 / 1,612 | identical |
| Age Young / Middle / Older / Unknown | 275 / 2,133 / 90 / 1,299 | 275 / 2,133 / 90 / 1,299 | identical |
| Lighting Dark / Normal / Bright | 3,255 / 14,315 / 1,012 | 3,255 / 14,315 / 1,012 | identical |
| **Distance Near / Medium / Far** | 5,457 / 2,213 / 398 | **5,514 / 2,193 / 907** | 8,068 → 8,614 |
| **Depiction Person / Non-person / None** | 356 / 352 / 8,583 | **369 / 368 / 8,554** | 9,291 → 9,291 |

Sources. Paper: Wake Vision, arXiv:2405.00892 — Table 5 in v5 (2025-06-02); the same counts,
cell for cell, appear in v6 (2026-04-30), the latest version. §21 is therefore a correct
transcription (checked independently against both versions). Measured:
`scripts/audit_subgroups.py` over `manifests/splits_v1.json`, built from the 11
SHA-256-verified `validation` shards of `Harvard-Edge/Wake-Vision`.

**What kind of divergence it is.** Every axis is mutually exclusive in the release: no record
carries more than one flag of the same axis, so this is not a semantics change (Far does not
overlap Near/Medium). Distance is a **coverage** change — 546 more person images are tagged,
mostly Far (+509). Depiction is a **reassignment** — the same 9,291 records are tagged, a few
moved from None to Person / Non-person. Distance tags occur only on `person = 1`; depiction
tags only on `person = 0`.

**Release identity — not established.** The Hugging Face card names no version. Its data
uploads are dated 2024-05-31, two days after Dataverse v4.0/v4.1 (2024-05-29); TFDS 1.0.0
says it is based on Dataverse v2.0. That suggests the mirror is v4.x, but this is inferred
from dates, not stated anywhere. It also does not explain the gap cleanly: v5 and v6 of the
paper postdate the release and still print the original table.

**Decision (user).**
1. **Operative values are the measured counts from the frozen manifest.** The paper's Table 5
   is kept as a documented reference. Tests assert the operative values; for the six
   divergent validation cells those are measured regression pins — the §13.3 kind, not
   independently derived — and are backed by independent structural checks (per-axis
   exclusivity; distance only on the person half; depiction only on the no-person half).
2. **§21 is reframed:** published reference values, superseded by measurement where the
   frozen artifact differs.
3. **§12.4.3's restricted-metric list is recomputed from measured TEST counts** once the
   test shards are in and audited — not inherited from the paper. Age: Older reproduced
   exactly on validation (90); its test count (paper: 276) is not yet measured. Note that
   the rule's own threshold (~1,000 test samples) already catches a slice the current list
   omits: Depiction: Person is 978 in the paper's test column. Far (paper 1,140) and
   Non-person depiction (paper 1,101) sit close to the line and may cross it either way.
4. `manifests/splits_v1.json` is **not hash-locked** until the test shards are in and their
   column of the audit is reviewed.

Also corrected: §12.4 said depictions are "the person half"; they are the no-person half.

**Consequence.** `far` and `person_depiction` are two of the four `shiftrep` slices (§11.3),
and distance and depiction are shift-evaluation axes: every N reported for them comes from
the manifest, and the paper's counts are quoted only as the published reference.

Invalidates: nothing (no evaluation has run).

---

## 2026-10-28 — One split-name prefix (`wv_*`); §13.2 risk–coverage property corrected

**Split names (user).** §8.2 named the primary eval `wake_vision_test` while `sealed_splits`
and `src/data/sealing.py` use `wv_test`, so `is_sealed("wake_vision_test")` was False — a
loader passing config names to the guard would not have sealed the test split. All three
config split names now share one prefix: `wv_train_quality`, `wv_validation`, `wv_test`.
`tests/test_schema.py` asserts the configured `primary_eval` is sealed and the train and
validation splits are not, so the names cannot drift apart again.

**§13.2 risk–coverage (user: "my error").** "Risk–coverage is monotone non-increasing in
coverage" is false: selective risk is not monotone in either direction (a wrong top-ranked
prediction followed by correct ones makes risk fall as coverage grows). A test for it either
fails on valid predictors or gets weakened until it tests nothing. Replaced by four
invariants that do hold: cumulative error count non-decreasing in coverage; risk ∈ [0,1];
risk at full coverage = overall error rate; AURC ≥ optimal AURC (excess AURC ≥ 0).

Invalidates: nothing (no loader or metrics code yet).

---

## 2026-10-28 — Metric definitions pinned before implementation (user-approved)

These change reported numbers, so they are fixed before any code exists.

- **ECE bins over [0,1], equal-width 10/15/20.** Binary top-label confidence is ≥ 0.5, so
  half the bins are structurally empty (15 bins ≈ 7.5 effective). Kept for comparability
  with the literature (Guo et al.); the paper states the caveat.
- **Adaptive (equal-mass) ECE, 15 bins: tied confidences stay in one bin.** Bins are formed
  on distinct confidence values, so the result is independent of input order; a fixture with
  every confidence at 0.5 yields a single bin. Tested for order-independence.
- **Two ECE formulations, same code, different input vector.** Headline: top-label —
  confidence `max(p, 1−p)` against "prediction correct". Secondary: positive-class —
  `p(person)` against "label is person". Disagreement means class-asymmetric
  miscalibration that top-label hides.
- **NLL clips probabilities to [ε, 1−ε] with ε = 1e-12, and reports how many it clipped.**
  Clipping is asymmetric across artifacts: FP32 and `boundary_int8` evidential outputs
  satisfy p̂ = α/S ∈ (0,1) and do not clip, but softmax saturates to 1.0 in float32, and a
  `full_int8` output is itself an int8 tensor whose dequantized grid can hit exactly 0 or 1.
  Clip counts are therefore recorded **per artifact** (cell × precision × variant) in every
  results JSON, so clipping is never mistaken for a calibration difference.
- **Risk–coverage thresholds are the distinct confidence values.** Tied confidences enter
  together, so the curve and AURC do not depend on input order.
- **Temperature scaling without scipy.** NLL of softmax(β·z) is convex in β = 1/T; fitted by
  numpy bisection on its derivative over clean validation. No new dependency, exact under
  `mypy --strict`.
- **§13.3 regression fixture is hand-computable:** ~10 samples with dyadic confidences
  (0.5, 0.625, 0.75, …) so every bin average and the ECE are exact in binary floating
  point, and the 1e-6 tolerance tests the code, not rounding.

Invalidates: nothing (pre-code).

---

## 2026-10-28 — Exact-tie counter, Table 2's saturation mechanism, Brier, §12.7 scope

**`full_int8` clips too (user accepted the correction).** Its α/S output is an int8 tensor;
the dequantized grid includes exactly 0 and 1. NLL clip counts are therefore recorded per
artifact. Consequence for Table 2: a `full_int8` − `boundary_int8` NLL gap partly reflects
**grid saturation** — confident predictions pinned to 0/1 and clipped — and is reported as
that mechanism, with clip counts beside the NLL, not as a pure calibration difference.

**Exact-tie counter `n_ties` (p̂ == 0.5), required in every results file**, same status as
`nll_clipped`. With ReLU evidence, e = (0, 0) gives α = (1, 1), S = 2, p̂ = 0.5 exactly — the
designed zero-evidence state, not a float accident. The argmax tie-break (kept, user
decision) sends every tie to "no person": a false-negative bias that concentrates under
shift. Caveat recorded with it: p̂ = 0.5 iff e₁ = e₂, not only at zero evidence. In FP32
non-zero equality is measure-zero, so ties ≈ zero-evidence events; in `boundary_int8` equal
non-zero evidence on the int8 grid is plausible; in `full_int8` any p̂ that rounds to the 0.5
grid point counts. The tie rate is therefore an **upper bound** on evidence collapse, looser
under INT8. An exact collapse counter (S == K, from evidence; FP32 and `boundary_int8` only)
was offered and not yet requested.

**Brier is positive-class.** `brier()` scores P(person) against the label, (p − y)², never
top-label confidence; the two-class sum form is exactly twice it. Documented in
`paper/methods_metric_conventions.md`.

**§12.7 built, scoped to `paper/` only (user decision).** `scripts/check_unsourced_numbers.py`:
`paper/tables/` must be byte-identical to a fresh `collect_results.py` run (hand edits and
stray files fail); elsewhere in `paper/`, decimal / percentage / scientific literals fail
unless the line carries `<!-- const -->` or `% const` for a definitional constant. ROADMAP.md
and DECISIONS.md are out of scope — they carry legitimate numbers, and a check that fires on
them constantly gets disabled. Runs in `make ci`.

Invalidates: nothing (no results exist).

---

## 2026-10-28 — Gate 3 evidence instrumentation; the per-artifact proxy asymmetry

**Added (user).** `src/metrics/evidence.py` → `evidence_diagnostics(evidence, labels)`:
- **Collapse count**: samples with total evidence Σe ≤ 1e-6, i.e. S ≈ K = 2. ReLU zero is
  exact in FP32 and in dequantized `boundary_int8` (the zero point maps to exactly 0.0);
  the tolerance also counts functionally-zero evidence. Compared as Σe, not S − 2: forming
  S and subtracting 2 loses low bits (caught by the tolerance-boundary test).
- **S percentiles P10/P50/P90**, separately for correct and incorrect predictions (linear
  interpolation; an empty group is null). S̄ is a mean and hides bimodality — mostly
  collapsed samples plus a few with huge evidence give a healthy S̄ and a broken model.
  §14 task 3.3 logs S̄ per epoch; Gate 3 reads these percentiles alongside it.

**Results schema.** `metrics.evidence` is **required** for evidential cells (C2, C4) at
FP32 and `boundary_int8`, and **must be null** for softmax cells (C1, C3) and for every
`full_int8` artifact. Table 1 gains a "Collapsed S≈2" column ("—" where null).

**The asymmetry, recorded beside the clip-count one.** Which collapse/saturation signals an
artifact can report depends on what its graph outputs:

| Artifact | NLL clipping possible | Exact ties (p̂ = 0.5) | Direct collapse (S ≈ 2, S percentiles) |
| --- | --- | --- | --- |
| Softmax, FP32 / INT8 | yes (saturation) | rare (equal logits) | n/a — no evidence |
| Evidential FP32 | no | ≈ zero-evidence events | **yes** |
| Evidential `boundary_int8` | no | zero or equal grid evidence | **yes** (dequantized evidence) |
| Evidential `full_int8` | **yes** (int8 grid hits 0/1) | upper bound, incl. rounding | **no** — outputs p̂ only |

`full_int8` therefore keeps the tie rate as its **only** collapse proxy, and that proxy is
the loosest one. A collapse comparison between head variants must say so; it cannot be read
off as like-for-like.

Invalidates: nothing (no results exist).

---

## 2026-10-29 — Test-column subgroup audit; one unlabelled test record (pending user review)

**Audit (task 0.10).** `scripts/audit_subgroups.py --split test` over the manifest rebuilt
from all 103 SHA-verified shards. Same pattern as validation: gender, age and lighting
reproduce Table 5's test column cell for cell; distance and depiction do not.

| Axis | Paper, Table 5 (Test) | Measured, manifest (Test) |
| --- | --- | --- |
| Gender F / M / Unknown | 2,157 / 3,918 / 4,940 | identical |
| Age Young / Middle / Older / Unknown | 884 / 6,595 / 276 / 3,837 | identical |
| Lighting Dark / Normal / Bright | 9,420 / 43,010 / 3,332 | identical |
| **Distance Near / Medium / Far** | 16,333 / 6,876 / 1,140 | **16,515 / 6,807 / 2,648** |
| **Depiction Person / Non-person / None** | 978 / 1,101 / 25,802 | **1,028 / 1,120 / 25,733** |

Under the 2026-10-28 subgroup ADR (item 1) the measured counts are operative; they are
pinned in `tests/test_subgroup_counts.py` as regression pins with the structural checks
(per-axis exclusivity, distance only on `person = 1`, depiction only on `person = 0`) now
run on test as well. Depiction again keeps its total (27,881) and reassigns; distance again
gains coverage, mostly Far (+1,508).

**Finding: one unlabelled test record.** `test` holds exactly one record whose `person`
label is the -1 sentinel: `13674278795_586e706fde_o.jpg` (manifest shard 15, row 1544).
Every flag on it is -1 **except `medium_distance = 1`**. Validation has none. The other
55,762 test records split 27,881 person / 27,881 no-person. The paper's test lighting column
sums to 55,762, which suggests the paper's counts exclude this record too. Consequences:

- Distance Medium (6,807) counts it, because the audit counts `flag == 1`.
- It has no ground-truth label, so it cannot be scored. The P1 loader / P5 evaluator must
  do *something* with it — exclude it (test N = 55,762) is the obvious candidate, but it is
  the user's decision and is **not** made here. Tests pin the record by filename so any
  change in the release shows up.

**§12.4.3 restricted-metric list, recomputed from measured test counts (ADR item 3).**
Strict threshold `< 1,000`: **Age: Older (276)** and **Age: Young (884)**. The paper's
counts would also have caught Depiction: Person (978); measured it is **1,028**, just over
the line. Whether "~1,000" should still treat it as restricted is flagged for the user.

**Still open for the user (blocks 0.8 hash lock):** review this test column; decide the
unlabelled record; confirm or widen the restricted list.

Invalidates: nothing (no evaluation has run).

---

## 2026-10-29 — Frame check (0.7b): no ordering artefact within parts 0–1; two limits

**Check.** `scripts/frame_check.py` → `artifacts/frame_check.json` (git SHA and manifest
SHA-256 inside; `artifacts/` is gitignored — regenerate with `python scripts/frame_check.py`,
deterministic at its fixed seed). For each binary label the frame carries (`person`, `depiction`), the
chi-square statistic of the label × shard table across the 60 frame shards, with a seeded
Monte Carlo p-value (binomial null at the pooled rate, same shard sizes). Pass criterion
**α = 0.01 per label, declared in `tests/test_frame_check.py` before the real frame was
run.** Both labels pass with wide margin; values in the artifact. The frame is internally
homogeneous: no sign of a mirror sorted by label within parts 0–1.

**Limit 1 — the subgroup-tag half of 0.7b cannot be done.** `train_quality` carries **no**
fine-grained subgroup tags: all 16 gender / age / distance / lighting / depiction-type flags
are the -1 sentinel on every frame record (`tag_availability` in the artifact; pinned by
`test_frame_carries_no_fine_grained_subgroup_tags`). The release tags subgroups on
validation and test only. Subgroup-tag rates of the frame against validation are therefore
not comparable, and no subgroup check of the training data is possible from this mirror.

**Limit 2 — homogeneity within the slice is not representativeness of the split.** The test
detects drift *inside* parts 0–1. A mirror ordered in coarse blocks (e.g. by source) could
put a homogeneous but atypical block in parts 0–1, and nothing short of fetching other parts
can rule that out. One signal is recorded, not interpreted: the frame's binary `depiction`
rate is higher than validation's (both in the artifact). It may reflect the splits' different
label quality (§6.1 label-error column: 6.8% vs 2.2%) or an atypical slice; this check
cannot tell which.

**For the user (not blocking P0):** whether Limit 2 matters enough to sample a shard or two
from other parts before P1 trains (~0.5 GB each at the link cap) is a §5.2-adjacent call
and is not made here.

Invalidates: nothing (no training has run).

---

## 2026-10-29 — User decisions on the test-column audit and frame check

Resolves the open items of the two 2026-10-29 entries above.

1. **Unlabelled test record: excluded at evaluation time, not from the manifest.**
   `13674278795_586e706fde_o.jpg` stays in `manifests/splits_v1.json`. The evaluation frame
   filters it out with a logged count, so **test N = 55,762**. The loader (P1 task 1.1)
   rejects any `person` label not in {0, 1}. The paper's test lighting column summing one
   short confirms the paper excluded the same record.
2. **Restricted-metric list (§12.4.3) frozen now, before any model runs:**
   **Age: Older, Age: Young, Depiction: Person.** Depiction: Person (measured 1,028) stays
   on the list: the ~1,000 cutoff is a round number, and a ~5% count change must not flip a
   metric choice. Frozen as `RESTRICTED_SLICES` in `scripts/audit_subgroups.py`, pinned by
   `test_restricted_list_is_frozen`; the threshold rule now only checks the frozen list
   still covers every slice under the cutoff.
3. **No subgroup tags on `train_quality` → a paper limitation.** The training frame's
   subgroup representativeness cannot be checked; the paper says so (P6 task 6.2).
4. **Frame probe before the hash lock.** One shard each from two distant parts (part 10,
   part 20), **check-only — never added to the training frame**, run through the 0.7b
   person and depiction checks at the same pre-fixed α = 0.01. A failure changes the frame,
   so it runs before 0.8.
5. **Hash lock (0.8) approved on two conditions:** (a) the frame probe passes; (b) a
   validation-vs-test side-by-side for distance and depiction shows the same direction
   (measured vs paper) on every cell, with test Far's measured/paper ratio within roughly
   ±25% of validation's. Both hold → lock, `make p0`, tag `phase-0-green`. Either fails →
   stop and show the table.

---

## 2026-10-29 — Frame probe (decision 4) passes; hash-lock conditions both hold

**Probe.** `manifests/hf_probe_shards_v1.tsv` lists shard 00000 of `train_quality` parts 10
and 20 (chosen by index before any of their data was read), fetched SHA-256-verified to
`~/data/wake_vision_hf_probe/` — a directory the frame's shard list never names.
`manifests/probe_v1.json` is their manifest, built by the same `build_manifest.py`; nothing
reads it except `scripts/frame_check.py --probe`. `tests/test_frame_probe.py` asserts the
probe's shards and filenames are disjoint from `splits_v1.json`.

**Result.** The 0.7b statistic over {frame, part 10 shard, part 20 shard} passes the
pre-fixed α = 0.01 for both `person` and `depiction` with wide margin (values in
`artifacts/frame_check.json`, regenerate with `python scripts/frame_check.py --probe
manifests/probe_v1.json`). This also resolves the frame check's Limit 2 signal: the frame's
higher binary `depiction` rate than validation's is shared by distant parts, so it is a
property of `train_quality`, not of the parts 0–1 slice. The frame is unchanged.

**Condition (b).** `test_test_divergence_has_the_validation_direction` (all six distance /
depiction cells move the same way vs the paper on test as on validation) and
`test_test_far_ratio_tracks_validation` (test Far's measured/paper ratio within ±25% of
validation's) pass.

**Consequence.** Both conditions of decision 5 hold: 0.8 locks the manifest hash.

---

## 2026-10-29 — Loader (task 1.1): preprocessing and read-order choices

§6.2 fixes resolution, normalization, channel order and the augmentation set; it does not
fix the following, so they are recorded here before any model trains.

- **Resize: direct to `r × r`, bilinear, antialiased** (`tf.image.resize`, `antialias=True`).
  No aspect-preserving crop or pad in the base preprocessing — the §6.2 random resized crop
  (task 1.2) is the only geometric transform on the training path. Antialiasing matters
  here because source images are far larger than 96 × 96; without it a bilinear downsample
  aliases. Revisit before 1.6 only if Gate 1 loops back on preprocessing (§15).
- **Output clipped to `[-1, 1]`.** The antialias filter has non-negative weights summing to
  1, so the exact result lies in `[0, 255]`; float32 rounding lands ~1e-7 outside the bound
  (reproduced in `test_preprocess_never_leaves_minus_one_one`). The clip removes rounding
  error only; it cannot hide a real range bug, which would be orders of magnitude larger.
- **Decode: `decode_image(channels=3)`** — the release stores PNG; grayscale is expanded and
  alpha dropped, both to RGB.
- **Read order: two-level seeded permutation** (shard order, then rows within each shard),
  drawn from `numpy.random.default_rng(shuffle_seed)` before `tf.data` sees a record. The
  order therefore depends on the seed alone, not on `tf.data` threading, and each shard is
  read once per pass (~0.5 GB in memory at a time). A two-level shuffle mixes less than a
  global one; it is adequate here because the frame check (0.7b) found label rates
  homogeneous across shards. `map` runs with `deterministic=True`. Per-epoch reshuffling is
  `train.py`'s job (seed + epoch), task 1.5.
- **Labels and sealing** follow the 2026-10-29 user decisions: the training path rejects any
  `person` label outside {0, 1}; `drop_unlabelled` exists only for sealed splits (which the
  train path cannot request), drops the -1 record with a logged count, and still rejects any
  other value. The manifest's SHA-256 is checked against the locked hash on every load.

Invalidates: nothing (no model has trained).

---

## 2026-10-29 — Augmentation (task 1.2): crop matched to the MLPerf VWW reference (user)

**User decision.** Scale 0.5–1.0, aspect 3/4–4/3, the same augmentation for the P1 baseline
and all four cells — **unless the MLPerf Tiny VWW reference is milder, in which case match
the reference**, since Gate 1 compares against it.

**The reference** (`mlcommons/tiny`, `benchmark/training/visual_wake_words/train_vww.py` at
commit `4addd0f`): Keras `ImageDataGenerator(rotation_range=10, width_shift_range=0.05,
height_shift_range=0.05, zoom_range=.1, horizontal_flip=True, rescale=1/255)`, applied to
images pre-resized to 96 × 96. Semantics read from the installed Keras source
(`keras/src/legacy/preprocessing/image.py`), not from memory: `zoom_range=0.1` becomes
`[0.9, 1.1]`, with `zx, zy` drawn **independently** per axis; the zoom matrix goes to
`scipy.ndimage.affine_transform`, which maps output to input coordinates, so `z < 1` is a
zoom-in (a crop keeping fraction `z` of that axis) and `z > 1` a zoom-out with edge fill.
**This is far milder than 0.5–1.0**, so the reference is matched.

**What is implemented** (`src/data/augment.py`, config `data.crop_axis_fraction`,
`data.horizontal_flip`): per-axis kept fraction ~ U(0.9, 1.0) independently, at a uniformly
random position, then the same resize-and-normalize as the unaugmented path; horizontal flip
with p = 0.5. Kept area 0.81–1.0, aspect 0.9–1.11 — the reference's zoom-in envelope.
Not carried over, because §6.2 ("flip + random resized crop, **nothing else**") is locked:
the reference's ±10° rotation, its zoom-out half (`z > 1`, which pads rather than crops),
and its separate ±5% shift (translation here comes only from crop placement, up to 10% of
an axis). Matching those would need a §6.2 change and an ADR; flagged, not done.

**Reasons beyond crop-induced label noise (user):**
1. **KD target / view mismatch.** Cached teacher logits (P2 task 2.6) are computed per
   image, not per crop. Any content-changing crop gives the student a KD target for a view it
   is not seeing, and that error sits on the calibration-transfer path the project measures.
   A milder crop means a smaller mismatch. **Flag for P2:** either accept and document the
   mismatch, or cache teacher logits for K fixed crops per image and have the student sample
   among them (K× one-time teacher cost, trivial storage). To be decided before 2.6.
2. **Shift-axis contamination.** Crop-induced person dropout concentrates on small subjects —
   the Far slice, which is a shift-evaluation axis. Aggressive cropping would contaminate
   training for an evaluation condition.

**Label independence.** No augmentation function receives the label, so no class-conditional
rule can exist (a model could learn one as a shortcut). Pinned by
`test_augmentation_never_receives_the_label` and `test_augmentation_is_label_independent`
(same images, different labels, same seeds ⇒ byte-identical pixels).

**Determinism.** All draws are stateless: record `i` of a pass uses seed
`(augment_seed, i)`, and the pass order is fixed by `shuffle_seed`. Augmented batches are
byte-identical across builds (tested on fixtures and smoke-checked on real shards).
Augmentation is refused on any split but `wv_train_quality`, and without a seed.

Invalidates: nothing (no model has trained).

---

## 2026-10-29 — Student (task 1.4): a port of the MLPerf VWW reference, as it actually trained

**Source.** `mlcommons/tiny` `benchmark/training/visual_wake_words/vww_model.py` at commit
`4addd0f` (Gate 1 is anchored on this model, §15). Ported layer for layer into
`src/models/student.py`: 3×3/2 stem conv with 8 filters, 13 depthwise-separable blocks with
pointwise widths 16, 32, 32, 64, 64, 128 ×6, 256, 256 and depthwise strides as in the source,
BatchNorm + **plain ReLU** after every conv (the source's own comment: "Keras uses ReLU6
instead of pure ReLU" — the reference does not), conv biases kept, 96×96×3 input, final
3×3×256 map. `tests/test_student.py` checks every one of these, and the parameter count
against a hand-derived count from the same spec.

**Depthwise kernels: matched to what the reference actually trained, not what its code
reads as.** The reference passes `kernel_initializer='he_normal'` and
`kernel_regularizer=l2(1e-4)` to `DepthwiseConv2D`. In tf-keras, `DepthwiseConv` forwards
those kwargs to the `Conv` base but builds the depthwise kernel from
`depthwise_initializer` (default `glorot_uniform`) and `depthwise_regularizer` (default
`None`) — read from `keras-team/tf-keras`
`tf_keras/layers/convolutional/base_depthwise_conv.py`, not from memory. So the reference's
depthwise kernels were Glorot-uniform with **no** L2. The port reproduces that; regular conv
kernels get `he_normal` + L2 1e-4 as written. Copying the reference's code literally into
Keras 3 would have silently changed its regularisation.

**Head.** Both heads pool with `GlobalAveragePooling2D` — numerically identical to the
reference's full-map `AveragePooling2D` + `Flatten`, and the same pooling the P0 evidential
head (`attach_head`) uses, so every cell differs only after the pool. Softmax head:
`Dense(2)` named `logits` (linear; kept addressable for KD at P2) + `Softmax`, as in the
reference. Evidential head: the P0 Dirichlet head in either export variant. `attach_head`
gained an optional `seed` for its dense kernel; existing behaviour unchanged without it.

**Initial weights are a pure function of the seed** (§13.2 "byte-identical initial
weights"): each initializer gets its own seed from `numpy.random.SeedSequence(seed)`, so
global Keras/NumPy RNG state cannot leak into a build, and no two layers share a draw.
Tested: same seed after perturbing global RNG ⇒ byte-identical weights; different seed ⇒
different; same seed ⇒ identical backbone weights under either head.

Not yet checked: INT8 conversion of *this* student (P0 0.13 used `keras.applications`
MobileNet) — task 1.8 converts and measures it.

Invalidates: nothing (no model has trained).

---

## 2026-10-29 — Roadmap amendments (user): spikes, KD selection, Teacher B, VWW test, authority, freeze

1. **Risk-first spikes.** After 1.6's softmax baseline: **1.6b** trains the evidential
   student on hard labels only (no KD), same pipeline, one seed, reporting accuracy, ECE,
   S̄ and collapse counts. **1.6c** is a throwaway end-to-end spike on a 20k-image subset of
   the frame, one seed, few epochs, two quick teachers (CE, focal), KD, ECE — diagnostic
   only, **never reported**; it tests whether the teacher axis shows any signal before the
   full grid. Gate 1 is unchanged. The 20k subset is a spike convenience, not the §5.2
   training-subsample decision, which stays deferred and the user's (§17).
2. **KD hyperparameters chosen once.** τ and λ_kd are selected **once, on C1, by validation
   NLL (never ECE)**, and held fixed across all four cells. Per-cell tuning confounds the
   teacher axis with temperature, and temperature is itself a calibration operation.
   τ-sensitivity becomes a separate ablation (§16 item 2). Task 2.8 changes accordingly.
3. **Teacher B is focal loss.** Label smoothing leaves the main grid: per the user, Müller,
   Kornblith & Hinton (NeurIPS 2019, "When does label smoothing help?") show label-smoothed
   teachers distil much less effectively, which would confound "better calibrated" with
   "worse teacher". Cited in related work (verify against the primary source before it
   enters `paper/`); label smoothing is at most an ablation. The schema keeps its
   `label_smoothing` key for that ablation (no schema change, item 6).
4. **Task 1.8b: VWW test set.** Defined by the source paper, read 2026-10-29 (Chowdhery et
   al., arXiv:1906.05721, HTML version): images from COCO2014 train+val (~115k); label
   *person* iff some person box has area > 0.5% of the image (`small_object_area_threshold
   = 0.005`); **accuracy is evaluated on the COCO2014 minival image ids (~8k)**, training on
   the rest. Labelling rule as implemented in `tensorflow/models`
   `research/slim/datasets/download_and_convert_visualwakewords_lib.py` (`area / (h·w) >
   threshold` on `category_id == person`); minival ids from
   `research/object_detection/data/mscoco_minival_ids.txt`, both at commit `feec308`.
   **Sized:** `val2014.zip` 6,645,013,297 B + `annotations_trainval2014.zip` 252,872,794 B
   (HTTP Content-Length, 2026-10-29) ≈ 6.9 GB, ~1 h at the link cap; `train2014` is not
   needed (VWW is never trained on). Download started 2026-10-29 to `~/data/coco2014/`,
   annotations first so minival ⊂ val2014 can be checked before the large file finishes.
   **Flag:** the MLPerf reference (`download_and_train_vww.sh`) does *not* build VWW from
   COCO; it trains on a pre-built Silicon Labs `vw_coco2014_96.tar.gz` (currently HTTP 403)
   with a 10% holdout, so the split behind §21's "~86%" may not be minival. Gate 1 follows
   ROADMAP §5.2 / the source paper (minival); the anchor's own test set is unverified.
5. **Decision authority.** Conventions that do not change what is measured (metric forms,
   tie-breaks, formatting, tooling) — decide, write the ADR, flag it in the summary, do not
   stop. Stop and ask only for §17 items or anything that changes the research question.
6. **Infrastructure freeze.** No new harness, schema or test-tooling features unless the
   next training run needs them.

**Conflicts resolved under item 5, flagged:**
- Gate 3's loop-back "KD fighting EDL → sweep λ_kd ∈ {0.3, 0.5, 0.7}" contradicted item 2.
  Now: λ_kd is never re-tuned per cell; if collapse persists after the β annealing
  loop-back, it is §17 stop-and-ask (it already was, as "persists after both loop-backs").
- Gate 2's loop-back "sweep γ ∈ {1,2,3} or ε ∈ {0.05,0.1}" — ε is label smoothing, out by
  item 3. Now γ only.

**1.5 training recipe, decided under item 5 (a convention, not a measurement change):**
the MLPerf reference's own recipe from `train_vww.py` at `4addd0f` — Adam, batch 32,
categorical cross-entropy, three stages of 20 / 10 / 20 epochs at learning rates 1e-3 /
5e-4 / 2.5e-4 — goes into the training config as the P1 baseline's starting point.
Revisit only through Gate 1's loop-backs.

Invalidates: nothing (no model has trained).

---

## 2026-10-29 — Gate 1 is a pipeline sanity gate on minival; the MLPerf figure is not an anchor (user)

**Decision (user).** Gate 1 is a pipeline sanity gate, not a reproduction claim. The 80.0%
FP32 floor stays, on VWW minival. "~86% expected" and the 84% band are dropped as targets:
the anchor figure comes from a different test set, training set and labelling rule, so it
was only ever a sanity band. Better anchor, in order: (1) a MobileNetV1 ×0.25 @ 96 minival
number in the VWW paper; (2) the published MLPerf checkpoint scored on minival by our own
code, only if its training set provably excluded the minival ids; (3) otherwise floor only,
and the Gate 1 report says plainly that the anchor's test set differs.

**Outcome of the search (2026-10-29), from primary sources:**
1. **VWW paper (arXiv:1906.05721, HTML):** no per-model numeric VWW result. VWW accuracies
   appear only as points in Figure 3 (no printed values) and as ranges in the text ("greater
   than 85% for the three models"). The only numeric MobileNetV1 ×0.25 @ 96 figure is on
   ImageNet. → no §21-quotable minival reference.
2. **MLPerf reference checkpoint:** excluded — its training set is shown to *include*
   minival-candidate images. `mlcommons/tiny`'s `download_and_train_vww.sh` trains on the
   Silicon Labs `vw_coco2014_96` set; `SiliconLabs/platform_ml_models`
   `eembc/Person_detection/buildPersonDetectionDatabase.py` (commit `4dc69a0`) builds it
   from **all of `train2014` and all of `val2014`** ("Training and validation sets
   combined", README), and the reference holds out a random 10% for validation. Minival ids
   come from COCO2014 val (subset check pending on the downloaded annotations), so the
   checkpoint has very likely trained on minival images. Its labelling also differs: a
   person **bounding-box** area > **2.5%** of the image (not segmentation area > 0.5%), and
   images whose only persons fall under the threshold are **dropped**, not labelled
   no-person. Its README reports 85.4% FP32 / 85.0% INT8 — on that random 10% holdout.
3. **→ Floor only.** Gate 1 passes on FP32 VWW-minival accuracy ≥ 80.0%, INT8 drop < 1.5%
   absolute, size ≤ 325 KB; the Gate 1 report states that no reference number exists on
   this test set and that the MLPerf/Silicon Labs figures are on a different set, training
   data and labelling rule.

**Flickr overlap check before Gate 1 (user).** Wake Vision filenames are Flickr photo ids
and COCO image records carry Flickr URLs. The training frame's ids are intersected with the
minival ids; any overlapping images are **excluded from minival evaluation** and the count
reported. Implemented with 1.8b's minival build.

**Müller, Kornblith & Hinton — verified (user, 2026-10-29)** against the arXiv abstract
(arXiv:1906.02629): "if a teacher network is trained with label smoothing, knowledge
distillation into a student network is much less effective." Supersedes the "verify before
it enters `paper/`" note in the amendments entry.

Invalidates: nothing (no model has been evaluated).

---

## 2026-10-29 — Minival checks: subset of val2014; Flickr overlap with the Wake Vision splits

Run on the downloaded `annotations_trainval2014.zip` and `mscoco_minival_ids.txt`
(`tensorflow/models@feec308`), no TensorFlow.

- **Minival ⊂ val2014, fully:** 8,059 unique ids, all in `instances_val2014` (40,504
  images), none in `instances_train2014`. This confirms the previous entry's exclusion of
  the MLPerf checkpoint: the Silicon Labs set is built from all of `val2014`, so every
  minival image was in its pool.
- **Flickr-id overlap** (Wake Vision filename prefix vs the photo id in each minival image's
  `flickr_url`; every minival URL parsed): **6** minival images share a Flickr id with the
  training frame (`train_quality` parts 0–1) and are excluded from minival evaluation under
  the user's rule — the reported Gate 1 N is 8,059 − 6 = 8,053 before labelling. The ids are
  recomputed and written by the 1.8b builder, not hand-copied.
- **Flagged, not decided:** **3** minival images also share a Flickr id with Wake Vision
  `validation` (used for checkpoint and Teacher B selection) and **8** with Wake Vision
  `test`. Only the training-frame overlap was in scope of the rule; whether the 3
  validation overlaps should also be excluded is the user's call.

Invalidates: nothing (no model has been evaluated).

---

## 2026-10-31 — INT8 export (task 1.7): one fixed clean rep set; `int8` names the softmax artifact

Convention decisions under §17 (they fix how artifacts are made, not what is measured);
flagged for the user.

- **One `cleanrep` for every cell and seed.** `quant.rep_seed: 0` (new schema key) draws the
  `quant.rep_samples` = 300 images, without replacement, from clean `wv_validation`. INT8
  ranges are then calibrated on the same images everywhere, so differences between cells
  are not partly differences in the calibration draw. The positions go into each
  artifact's `.json` sidecar.
- **`cleanrep` stays inside validation metrics.** §11.3 requires excluding the `shiftrep`
  indices (task 4.3) from clean-validation metrics. It says nothing of `cleanrep`. The
  reported numbers are on `test` and VWW minival, which `cleanrep` never touches.
  Validation is used for selection (checkpoint, τ/λ_kd, Teacher B); the 300 images only set
  quantization ranges, never weights, so they are left in.
- **Precision name `int8` for a softmax head.** §8.1 names only the evidential variants
  (`full_int8`, `boundary_int8`). A softmax head has no boundary to split at, so its single
  INT8 artifact is `{cell}_s{seed}_int8_cleanrep.tflite` (e.g. the P1 baseline).
- **Converter settings = Gate 0's** (`scripts/test_tflite_ops.py`): `Optimize.DEFAULT`,
  `TFLITE_BUILTINS_INT8` only, int8 input and output.

Invalidates: nothing (no model has been exported).

---

## 2026-11-01 — Gate 1 instruments (tasks 1.8, 1.9): TFLite Micro for the arena, results schema extended

Convention decisions under §17; flagged for the user.

- **Dependency: `tflite-micro`** — the only direct measure of the arena §12.1 requires, from
  the §7 deployment runtime; no TensorFlow dependency. PyPI publishes dated dev wheels only,
  so the exact version is pinned and locked.
- **Arena = the smallest tensor arena with which the model allocates and invokes**, found by
  bisection in `src/quant/footprint.py`. It includes the interpreter's recording allocator,
  so it reads slightly above a bare production build.
- **KB is decimal** (`bytes / 1000`), the stricter reading of §15's 325 KB limit: a pass holds
  under either convention.
- **Results schema gains cell `baseline` and precision `int8`.** Gate 1's artifacts sit outside
  the grid and could not otherwise be recorded. `scripts/collect_results.py` groups by what
  it finds, so a baseline scored on `wv_test` would form its own Table 1 row.
- **`manifest_sha256` in a VWW result is the hash of `manifests/vww_minival_v1.json`**, the
  manifest of the data that was scored.

Invalidates: nothing (no model has been evaluated).

**Open, for the user:** §14 P1 and §15 Gate 1 ask for a Wake Vision test number at P1, while
§6.4 and CLAUDE.md seal `wv_test` until P5. `src/evaluate.py` reaches VWW test only until this
is decided.

---

## 2026-11-01 — The seal is default-deny; P1 records Wake Vision validation, not test

User decision, closing the question left open in the Gate 1 instruments entry above.

**The contradiction.** §14 P1, §15 Gate 1 and CLAUDE.md asked for a Wake Vision test number at
P1, while §6.4 and §1.1 seal `wv_test` until P5. The guard only blocked `train.py` and
`sweep.py`, so an evaluator could have read the split without any error.

**P1 records Wake Vision validation accuracy instead (user).** Its purpose is diagnostic: if the
VWW floor fails, validation tells a domain gap (validation healthy, minival low) from a pipeline
bug (both low). `src/gate1.py` prints it beside the floor. Its value cannot fail the gate; only
its absence can, so "recorded" is enforced rather than assumed. §5.1, §14, §15 and CLAUDE.md are
corrected in this commit.

**Default-deny seal (user).** `require_unsealed` raises from every caller unless
`SHIFT_UNSEALED` is set, replacing the `train.py`/`sweep.py` blocklist and its stack inspection.
Conventions chosen under §17:

- The flag is a committed constant in `src/data/sealing.py`, not an argument, environment
  variable or CLI option, so opening the seal can only be a visible one-line diff. Only the P5
  commit tagged `shift-unsealed` sets it. §6.4 had placed the flag in `evaluate.py`; the guard
  cannot import that module (it would pull TF into the guard), so it moved.
- The loader also checks each shard's own split in `make_dataset`, so a hand-built `Records`
  naming another split cannot reach sealed pixels.
- Tests of how the loader treats a sealed split once open set the flag with `monkeypatch`; their
  assertions are unchanged. They run in the state P5 will run in. One of them reads the real
  manifest's test labels to count N = 55,762, a count already fixed in the 2026-10-29 entry.

**What the guard does not cover.** It guards the loader, the only code that reads image pixels.
`scripts/build_manifest.py` read test labels and subgroup tags (never images) to build the
locked manifest, and the Gate 0 audits read those columns from the manifest. Those are counts,
not model outputs, and stay as they are. A script calling `polars` directly on a test shard
would not be stopped by a Python guard; none exists.

**After P5 the flag is open for every caller**, `train.py` included, because the blocklist is
gone by request. No training is planned after P5; a late seed rerun would rely on `train_split`
coming from the config.

Invalidates: nothing (no model has been evaluated).

---

## 2026-11-01 — Training checkpoints every epoch and resumes byte-identically

User decision, before the 50-epoch baseline. Conventions under §17:

- **Layout.** `{out}/checkpoints/{stem}/epoch_NNN.keras` (weights and optimizer state) and
  `epoch_NNN.json` (provenance and finished epochs). The JSON is written last and is the commit
  point, both by atomic rename. Only the latest epoch is kept, which matters for P2's teachers.
- **Running the same command resumes.** Seeds come from (run seed, epoch), and Keras restores the
  optimizer, so the resumed run ends byte-identical to an unbroken one. Tested mid-stage, at a
  stage boundary (where the recipe wants a fresh optimizer) and after a hard kill in a fresh
  process.
- **A resume is refused** if cell, seed, head, splits, manifest, TF version or config differ, or
  if `src/`, `configs/`, `pyproject.toml` or `uv.lock` changed since the starting commit: one
  model must not carry one SHA while trained by two versions of the code. Commits touching only
  docs or tests may land during a run. History keeps the starting SHA and lists any resumes in
  `resumed_after_epochs`.

---

## 2026-11-01 — TFLM probes run in their own process; the footprint test uses a trained student

Found when the arena measurement first ran. TFLM killed the whole Python process in two ways:

- **A very small arena segfaults** (seen at 0 and 16 bytes) rather than raising.
- **An untrained student aborts at any arena size**, silently, while constructing the
  interpreter. Untrained, its activations collapse with depth, so the converter emits
  quantization scales near zero. After 30 training steps the smallest scale is several orders of
  magnitude larger and the same architecture allocates and invokes. Ruled out on the way: TF in
  the same process, op count, width, byte size, interpreter config, and the wheel version (every
  wheel from 2026-09-30 on behaves the same; older ones did not import here).

**Decisions.** `footprint.allocates_and_invokes` runs each attempt in a child
(`src/quant/tflm_probe.py`), and a TFLM failure or a crash signal both mean "does not run". Any
other child failure raises, so a broken instrument cannot read as a model that does not fit.
`tests/test_model_size.py` measures a student trained for 30 steps, and asserts the untrained
one is reported as not running. The bisection costs about one child per bit of the limit.

**Consequence.** A network whose activations genuinely collapse would make `arena_bytes` raise
at export. That is a true signal: such a model is not deployable on this runtime. Worth
remembering when reading evidence collapse at P3.

Invalidates: nothing (no model has been evaluated).

---

## 2026-11-01 — GPU-only determinism flags replace `enable_op_determinism`

User decision, before the 50-epoch baseline.

**Why.** `src/throughput.py` found the student input-bound. The cause was
`enable_op_determinism`: it serialises `tf.data` and disables XLA. The pipeline does not need it,
because its seeds are stateless; its batches hash the same with it off.

**What replaces it.** `TF_CUDNN_DETERMINISTIC=1` and `XLA_FLAGS=--xla_gpu_deterministic_ops=true`,
set in `src/determinism.py` (via `src/__init__.py`) and `scripts/env.sh`, recorded in each run's
provenance, and part of what a resume must match. `TF_CUDNN_DETERMINISTIC` alone was not enough:
hashes differed until the XLA flag was added. Training now runs under XLA. No model had been
trained, so nothing is invalidated. The pre-resized cache was not needed, so pixels are unchanged.

**Evidence** (`scripts/verify_training_determinism.py`, 2 epochs on 8,000 real images): two fresh
processes and a hard kill then resume are byte-identical in weights, optimizer state and epoch log,
and a different seed differs.

**XLA autotuning (user's condition).** OpenXLA states that `--xla_gpu_exclude_nondeterministic_ops`
disables live autotuning benchmarks and picks the first valid deterministic configuration
(openxla.org/xla/determinism), and `--xla_gpu_deterministic_ops` is a superset of it
(openxla/xla#12520; #31732 implements `select_first_config` from either flag). So
`xla_gpu_deterministic_ops` disables timing-based autotuning. That is documentation, not a check of
TF 2.21's pinned XLA, so the check was also run beside a GPU job: **3 of 3 completed load runs
matched** the idle digest. The other 5 attempted load scenarios failed with `cudaSetDevice() ...
out of memory` at process start, before any training step, so they are harness failures and not
determinism evidence either way. The user accepted this evidence
(`docs/BLOCKERS.md`, resolved by decision).

**The guard this loses.** `enable_op_determinism` raised on any op without a deterministic GPU
kernel. XLA still refuses such an op when it compiles it; nothing refuses one outside XLA. ROADMAP
§13.6 therefore requires every new training configuration to pass the two-process check before its
first real run, as part of its task's acceptance test.

**Fallback, if a later configuration fails that check:** not the cache and not the slow path. Drop
bit-exact training determinism only, keep the byte-identical data pipeline, and treat
reproducibility as "within seed tolerance", relying on the 3-5 seeds the design already requires.
That would need its own ADR.

---

## 2026-11-02 — Teachers train without the determinism flags; hashed artifacts are the boundary

User decision, recorded before task 2.2.

**Decision.** Teachers train with `TF_CUDNN_DETERMINISTIC` and `--xla_gpu_deterministic_ops` off,
autotuning on. Teacher checkpoints and the logit cache are hashed and become the reproducibility
boundary. Student runs stay bit-exact from the hashed cache, and seed variance is measured on
students, so teacher-run variance never enters it. Retraining a teacher is "reproducible within
tolerance", not byte-identical.

**Evidence.** ResNet-50 at 224, batch 32, on synthetic data, TF 2.21 (one short timed run each):

| Flags | First 2 steps incl. compile | 20 steps |
| --- | --- | --- |
| None | 37 s | 3.0 s |
| `TF_CUDNN_DETERMINISTIC` only | 34 s | 3.0 s |
| Both | 499 s | Not finished when the 600 s limit ended the run |

So the XLA flag is the cause, in both compile and step time, and cuDNN determinism costs nothing
here. **Not separated:** whether autotuning being off is what costs this, as the user expects and
as is likely, or the deterministic kernel lowerings the same flag enforces. No deeper XLA
debugging, by decision: the plan holds either way.

**What 2.2 must do.** `src/__init__.py` and `scripts/env.sh` set both flags for everything today,
so the teacher entry point needs a deliberate, tested way to run without them, chosen at 2.2. It
must not weaken the flags for students: student training must keep refusing to run without them.

**Consequences.**
- §13.6: teachers leave the two-process check; a teacher task instead records the hashes of its
  checkpoint and logit cache. Student configurations, including every KD one, still pass it.
- A KD student run must verify the cache hash before training, or it is not bit-exact from
  anything. This belongs to 2.6.
- **Limitation for the paper:** the grid trains one teacher per axis. Seed variance on students says
  nothing about how much a retrained teacher would differ, so an A-vs-B difference rests on one
  training run of each and its seed spread does not bound teacher-run variance. Earlier designs
  had this too; it is stated here because the boundary now makes it explicit.

Invalidates: nothing (no teacher has been trained).

---

## 2026-11-02 — Three teachers per objective, paired with student seeds

User decision. Amends §5, §10, §12.5, §14, §15 Gate 2 and §16. Supersedes the "Limitation for the
paper" in the entry above: a validity flaw in the core claim, not a limitation to footnote.

**The flaw.** With one teacher per objective, a difference between the two teacher columns of the
grid rested on one training run of each. Student seed spread could not bound how much a retrained
teacher would differ, so the teacher axis had no error bar on its own source of variance.

**Decision (user).**
- Train 3 teachers per objective (A: CE, B: focal), seeds 1-3.
- Pair teacher seeds with student seeds: student seed s in C1/C2 distils from Teacher A seed s, and
  in C3/C4 from Teacher B seed s. Seed spread then covers teacher-instance variance. Student run
  count stays 4 cells x 3 seeds.
- Gate 2: each teacher seed selects its checkpoint by the same rule (lowest validation
  adaptive-ECE, accuracy within 1% of the matched Teacher A seed). The separation test compares
  mean Teacher B and Teacher A ECE across seeds, with spread.
- Cut order: teacher seeds rank with student seeds, last. Two teacher seeds per objective is the
  floor.
- Re-estimate P2 compute once the first real teacher's epoch time is known.
- Approved: a tested teacher opt-out from the determinism flags in 2.2 that cannot weaken them for
  students, and a cache-hash check before any KD student trains (2.6).

**Conventions needed to apply it, decided under §17 and flagged for the user:**
1. **Teacher A's accuracy reference.** "Within 1% of the matched Teacher A seed" is circular for A,
   whose own selected checkpoint sets the reference. A seed s picks the lowest validation
   adaptive-ECE among its checkpoints within 1.0% of that seed's own best validation accuracy.
   B seed s then uses the accuracy of A seed s's selected checkpoint.
2. **Selection needs every epoch's teacher weights until the run ends**, because the limit is only
   known then. `src/checkpoint.py` keeps only the latest for resume; 2.3 keeps the rest until
   selection, then deletes the unselected ones.
3. **An inconclusive separation does not pass Gate 2.** A gap of at least 1.5 points that does not
   exceed its seed spread is inconclusive (§12.5) and goes to the γ loop-back.
4. **One focal γ per objective, not per seed.** The loop-back sweep compares γ on the mean across
   seeds; picking γ per seed would make the teacher seeds different objectives.
5. **τ and λ_kd are still chosen once:** on C1, student seed 1, distilling from Teacher A seed 1.
6. **At the two-teacher floor,** student seed 3 distils from teacher seed 1, and results report the
   teacher count beside the spread. §16's "below 3 the paper has no claim" still applies to student
   seeds. A claim about the teacher axis at the floor rests on 2 teachers per objective.
7. **Seeds are exactly 3,** no longer "3-5, 5 preferred": each extra student seed needs two more
   teachers under the pairing.

**Follow-through, in the tasks that own it:** results gain teacher objective, teacher seed,
checkpoint SHA and cache SHA (§8.1); `configs/experiment_schema.yaml` still names one
`artifacts/teacher_b.keras` and changes at 2.2, since this entry is docs only.

Invalidates: nothing (no teacher has been trained).

---

## 2026-11-02 — Teacher selection revised; Gate 2 separation pre-registered

User decision. Revises the entry above. Its Gate 2 rule and its conventions 1, 2, 3 and 6 are
superseded here; conventions 4, 5 and 7 are approved as written.

**Teacher A is selected on best validation accuracy, as is standard.** Selecting the control on ECE
would early-stop it into a calibrated teacher and shrink the gap being measured. Teacher B seed s
takes the lowest validation adaptive-ECE among checkpoints within 1.0% of the accuracy of A seed s's
selected checkpoint.

**Paper framing.** The teacher axis is a "calibration-aware recipe" (focal loss plus ECE-based
checkpoint selection) against standard CE selected on accuracy. The two differ in both respects, so
a gap between them must not be attributed to focal loss alone.

**Selection runs online; no per-epoch weight retention.** A seed s trains before B seed s. A keeps
its best-accuracy checkpoint so far, and B knows its accuracy threshold before it starts. A B seed
with no epoch inside the threshold has selected nothing, and goes to the γ loop-back. Selection
state must survive a resume along with the rest of the checkpoint.

**Gate 2 separation, pre-registered.** Pass if and only if both hold:
- every B seed's selected adaptive-ECE is below every A seed's (complete rank separation, one-sided
  permutation p = 1/20 at 3 vs 3);
- the mean gap is at least 1.5 points.

Spread is still reported beside the gap. The γ sweep is capped at {1,2,3}; still failing after that
is §17 stop-and-ask.

**At the two-teacher floor, teacher-axis claims are descriptive only.** Complete separation at 2 vs
2 is p = 1/6, and reusing teacher seed 1 for student seed 3 means the spread does not fully cover
teacher variance. The paper states both if the floor is used.

---

## 2026-11-02 — Gate 1 FAILED on first run; P1 closed by user decision

**Outcome, on record.** `make p1-gate` exit 2. FP32 VWW test accuracy 0.7985 against the
0.80 floor, N = 8,053: a margin of 0.0015, or 0.34 of a binomial standard error (0.0045). INT8 drop
0.0052 and size 319.1 KB pass. **Gate 1 stays FAILED.** `src/gate1.py`, its floor and `make p1-gate` are
unchanged, no retrain was run to pass it, and no `phase-1-green` tag exists.

**Decision (user).** P1 closes by the user's decision on the diagnostic evidence below, not by
changing the threshold until the gate passes. The aligned figures below are labelled post-hoc
diagnostics, not a pass. Numbers: `results/diagnostics/baseline_s1_fp32_gate1_diagnostics.json`
(`scripts/gate1_diagnostics.py` at `fdccd60`), written outside the glob behind the paper's tables.

**Ruled out.** Channel order (swapping lowers accuracy); inference-mode or BatchNorm fault (whole
training frame in inference mode: 0.8791, N = 104,020, close to training-mode accuracy); INT8 fault;
label balance.

**Why the definitions differ, from the primary sources (arXiv:2405.00892, read 2026-11-02).**
- Wake Vision (Quality) training: "by default, exclude far-away persons, i.e., those that take up
  less than 5% of the image".
- Validation and test relabelling (Appendix J): labelers were told to mark "person" if "a person
  was present anywhere in the image". That is a different definition from the training rule.
- VWW: 0.5% (arXiv:1906.05721, and `small_object_area_threshold` in the TF script).
- Distance tags (Section 3.3): near >60%, medium 10-60%, far <10% of the image. **Far is not the 5%
  cut.**

**The 2.5% rule, sourced.** It is not VWW's rule. `SiliconLabs/platform_ml_models`,
`eembc/Person_detection/buildPersonDetectionDatabase.py` at `4dc69a0`: `areaRatio=.025`,
`useBoundingBoxArea=True`, comment "If not skip image altogether"; README: "Person mimimal bounding
box 2.5%". This is the set the MLPerf reference trains on. Read directly on 2026-11-02; it confirms
DECISIONS.md 2026-10-29.

**Post-hoc diagnostics on VWW test, labelled as such; neither is a pass.** Same model, same images,
labels rebuilt from non-crowd COCO bounding boxes, sub-threshold images dropped:
Silicon Labs rule (>2.5%) 0.8183, N = 7,178, 875 dropped; Wake Vision rule (>5%) 0.8342,
N = 6,799, 1,254 dropped. These are chosen after seeing the result. Neither reproduces the
reference's test set, which was a random holdout of a different pool.

**User check 1: mean p(person) on the training frame.** 0.4695 against a base rate of
0.5012, a gap of -0.0317. Recall 0.8507, specificity 0.9076. So the model under-calls
persons a little even on the data it trained on, consistent with but not proving asymmetric label
noise. Validation's larger gap is a train/validation difference; these are images the model has
already seen, so this check cannot separate shift from generalisation.

**User check 2: the 677 no-distance-tag validation positives, recall 0.0798.** Cross-tab: `body_part` is
constant (1 on every validation record), so it cannot discriminate; depiction flags are 0 on all of
them, since depiction occurs only on negatives; gender and age flags are 0 on all of them. Joined to
Open Images validation boxes: **all 677 have no non-depiction person box**, and all have boxes
for something else (Car 437, Wheel 312, Land vehicle 124). A 24-image look (not a measurement): object-centric photos, mostly cars
and boats, with an incidental bystander or driver, and a few with no person visible at thumbnail
size. Best explanation: "person anywhere" human relabels on object-centric images. A distance tag
needs a box, so they have none. Whether some are label errors is not established.

**User check 3: where the misses are. Arithmetic confirmed.** Near 1,287 + medium 869 = 2,156 of
3,491 validation misses (0.618); far 712 + untagged 623 = 1,335. Near recall 0.7666
against training-frame recall 0.8507. **The labelling rule explains the tail, not the bulk.** The
bulk is not explained. A 24-image look at missed near persons (not a measurement): roughly a third
are body parts only, the rest close-ups, costumes and studio portraits. The paper counts body parts
as persons by default. Unconfirmed: body-part sensitivity, the frame being a slice of
`train_quality`, model capacity at this resolution.

**P1 finding: calibration-in-the-large.** On Wake Vision validation, mean p(person) is
0.363 against a 0.50 base rate (gap -0.137). Positive-class ECE is 0.137 against top-label 0.073: the
bias is one-directional, and top-label ECE understates it. VWW test gap: -0.069. Training
frame gap: -0.032. One seed, so no spread exists yet; this is a description of one baseline,
not a delta.

Invalidates: nothing. Training ran at `6536471`; the artifact is unchanged.

---

## 2026-11-02 — Model selection uses an in-definition validation frame (user)

**Decided after the P1 diagnostics and before any P2 selection.** No teacher has trained and no τ, λ
or checkpoint has been selected on any validation frame. The choice of frame was made with knowledge
of the baseline's validation behaviour, and the paper must state that.

**Decision (user).** Model selection (τ/λ, the Teacher B checkpoint, Gate 2) uses an
**in-definition validation frame: negatives plus near- and medium-tagged positives**, justified by
Wake Vision's documented 5% training rule. **Full validation and the far slice are reported as
shift.** Frame on this baseline: N = 16,998, against 18,582 in full.

**Conventions needed to apply it, decided under §17 and flagged for the user:**
1. **Teacher A's selection uses the frame too.** Gate 2's selection row covers both teachers, and B's
   "within 1.0% of A" compares accuracies, which must be on one frame.
2. **Untagged positives are reported with the shift slices.** They are neither near nor medium.
3. **Defined from the locked manifest's tags alone,** so it needs no external data and
   `manifests/splits_v1.json` does not change. Code moves from `scripts/gate1_diagnostics.py` into
   `src/` when the first selection needs it (task 2.2b).
4. **Sealed splits are untouched.** The frame is a validation selection device. P5 reports test
   as planned.

**Known limits of the frame, measured on the Open Images boxes.**
- **Tags approximate the 5% rule; they do not implement it.** Of 7,707 frame positives, 391 have a
  largest person box under 5% and 287 have no person box.
- **The far slice is mostly, not wholly, out of rule.** 714 of 907 far positives are under 5% and
  141 are at or above it. Recall still rises with box size: 0.284 at 0.5-5%, 0.538 at 5-10%, 0.745 at
  10-60%, 0.802 above 60%.
- **The frame's base rate is 0.4534,** not 0.50, because positives leave and negatives stay.
- **It does not remove the bias.** Frame mean p(person) 0.3757 against that base rate, a gap of
  -0.0777; recall 0.7203, specificity 0.9296. Most misses stay in the frame.

**Open for the user, not changed here.** On the frame, top-label ECE is 0.017 and positive-class
ECE is 0.078. ROADMAP says "adaptive-ECE" for Teacher B and Gate 2's separation without naming a
form; top-label is the headline form (metric conventions entry), and it cannot see this
one-directional bias. The form must be fixed before 2.3.

Invalidates: nothing (no selection has run).

---

## 2026-11-02 — Gate 2 ECE form and noise floor; §5.2 training half; spikes; frame conventions (user)

**Decided before any teacher has trained or any teacher ECE has been read.** P2 work waits until the
presentation assets are done.

1. **ECE form.** Teacher B selection and Gate 2's separation use **top-label adaptive ECE**
   (`top_label_adaptive15`), with positive-class reported beside it. On the in-definition frame every
   equal-width bin under-predicts, so positive-class ECE collapses to the gap between mean p and the
   base rate, and selecting on it would select for bias correction.
2. **Gate 2 gap criterion (replaces the 1.5-point mean gap in the 2026-11-02 teacher-selection
   entry).** Pass requires the existing complete rank separation **and** a mean gap at or above an
   **absolute ECE-gap floor set from the measured bootstrap noise of ECE on the in-definition frame**.
   A relative criterion was considered and rejected: a large ratio between two very small ECEs can be
   noise. **The noise is measured and the floor fixed before spike 1.6c or any teacher ECE is read.**
   The method and the floor's value get their own entry when measured.
3. **Spikes 1.6b and 1.6c stay, non-blocking.** 1.6b runs once the evidential loss exists, 1.6c once
   teacher and KD code exist. 1.6c reads teacher ECE, so it follows the floor in item 2.
4. **§5.2 training half: no subsampling within the 104,020-image frame.** `subsample: null` stands.
   This closes task 2.1.
5. **Frame conventions approved:** Teacher A also selects on the in-definition frame; untagged
   positives are reported with the shift slices (2026-11-02 frame entry, conventions 1 and 2).

**Follow-through.** ROADMAP §15's Gate 2 table still prints the 1.5-point gap. This entry supersedes
it, and the table is amended when P2 starts.

Invalidates: nothing (no selection has run).

---

## 2026-11-10 — Gate 2 ECE-gap floor measured (convention, §17; flagged for the user)

Measured before any teacher ECE was read, on the seed-1 baseline student only, by
`scripts/ece_noise_floor.py` at `4c0c75c` (`results/diagnostics/gate2_ece_noise_floor.json`):
top-label adaptive-15 ECE resampled 2000 times over the N = 16998 in-definition frame
(bootstrap seed 0) gives sd 0.00222, so **Gate 2's absolute ECE-gap floor is
0.0062** (`1.96 * sqrt(2) * bootstrap_sd`: the 95% noise of a gap between two independent estimates;
teachers scored on the same images share noise, so this errs conservative). A student's ECE noise
stands in for a teacher's; if a teacher's own bootstrap sd is larger, Gate 2 uses the larger. This is
the entry item 2 of the 2026-11-02 Gate 2 entry required. Invalidates: nothing.

---

## 2026-11-10 — Teacher fine-tune recipe and the one-hour demo schedule (convention, §17; user-sized)

**Recipe** (§5 fixes only ResNet-50, ImageNet-pretrained, 224×224): physical batch 64 with 2-step
gradient accumulation (effective 128, §3), mixed float16 with a float32 output, BatchNorm in
inference mode throughout, a frozen-backbone head warm-up, then the backbone released, with a fresh
Adam at each stage, and online best-accuracy selection on the in-definition frame. **Schedule, provisional, sized for the
presentation:** 1 frozen epoch at 1e-3, 8 at 1e-4, 1 at 1e-5 (10 epochs). The user asked for about one
hour. A timing check with this exact config measured 435 img/s frozen,
360 img/s unfrozen and 833 img/s validation
(about 55 min). It replaces the 16-epoch placeholder, which never ran. The earlier
throughput figure was measured under the old op-determinism flags, which teachers no longer use. The paper's teachers rerun
this recipe or record why not. Invalidates: nothing (no teacher has trained).

---

## 2026-11-10 — Provisional KD settings and the single-view logit cache (user, for the presentation)

**τ = 4, λ_kd = 0.5 are provisional, pre-sweep values** (the schema's `kd` section), used for the
presentation's C1 and C3 students. Task 2.8 still sweeps τ ∈ {2, 4} × λ_kd ∈ {0.5, 0.7} on C1 by
validation NLL, and any C1/C3 result reported in the paper uses the swept values or is rerun.
**The logit cache is single-view:** logits are taken from the full unaugmented 224×224 image. The
student trains on random resized crops (kept fraction U(0.9, 1.0)) and flips, so the KD target is
for a slightly different view. The augmentation is mild, so this is accepted for now, and the
mismatch is measured before 2.8. **The teacher's logits on its own training images** are sharper
than on unseen ones. τ = 4 softens them, and the short teacher schedule limits memorisation. Recorded
as a limitation. **Softmax students** take z_S as log p_S (exact up to float32's smallest normal),
so training, checkpoints and INT8 export keep the baseline's model unchanged (`src/losses/kd.py`).
Validation scores plain CE, so `val_loss` is the NLL that 2.8 selects on. Invalidates: nothing.

---

## 2026-11-10 — Presentation demo: separate TFLite-only environment on native Windows (user)

`demo/` has its own `pyproject.toml` and `uv.lock` and its own `demo/.venv`. The root `uv.lock` is
unchanged, and nothing in `src/` imports the demo. Dependencies, one line each: **streamlit**, the web
app; **ai-edge-litert**, the TFLite runtime with Windows wheels, so the demo needs neither
TensorFlow nor WSL; **numpy**; **pillow**, for decoding, EXIF rotation and resizing; **pytest** (dev),
the demo's tests. Every model is served as TFLite: INT8 students as exported, and FP32 models
converted by `scripts/build_demo_assets.py`. The teacher is rebuilt in float32 first and checked
against its Keras self. All displayed metrics are copied by the builder from `results/*.json` or
computed from the evaluators' per-image predictions. The live path's PIL resize differs from the
evaluated TF resize, and `demo/tests` bounds the gap on real images. Single seed, no spread, stated
on every page. Invalidates: nothing.

---

## 2026-11-10 — Teacher B: focal loss and the selection margin read as one point (convention, §17; flagged)

`src/losses/focal.py`: `FL = -(1 - p_t)^γ log p_t`, with no class weight α, because the schema carries only
`teacher.focal_gamma`; γ = 0 is CE. Teacher B uses Teacher A's recipe and the presentation schedule (its
2026-11-10 entry). Its selection runs online: per epoch, the top-label adaptive-15 ECE on the
in-definition frame (`val_ece`, Gate 2's form). It keeps the lowest among epochs with `val_accuracy` ≥ Teacher A seed s's
selected accuracy − 0.01. **"Within 1.0%" is read as one percentage point absolute.** Read as relative
it would be about 0.9 point at this accuracy. A run with no epoch inside selects nothing and writes no
checkpoint (`make train-teacher-b` exits 3), which is the γ loop-back. Invalidates: nothing.

---

## 2026-11-10 — `make ci` runs each non-heavy test module in its own process (tooling, §17)

After this session's KD tests were merged, the single-process `pytest -m "not heavy"` grew to
7.4 GB RSS plus 8 GB swap, filled WSL's cap and stalled the distro, so the run was killed. `make ci`
now runs one pytest process per `tests/test_*.py` with `--cov-append`. Every test still runs, and
coverage is still combined. A module whose tests are all `heavy` (pytest exit 5) is not a failure.
The heavy set, the 100% metrics coverage gate and the determinism checks are unchanged
(`tests/test_make_ci.py`). Invalidates: nothing (no test is skipped or narrowed).

---

## 2026-11-12 — Generated paper and project report; document tooling outside the lockfile (convention, §17; flagged)

The user asked for a full project report and a research paper. Both are **generated**: prose templates
in `paper/templates/*.html` hold placeholders only, and `scripts/build_report.py` fills them from
`results/*.json`, `results/diagnostics/*.json`, training histories and the schema, then prints PDFs with
headless Edge to `artifacts/report/` (git-ignored, regenerated on demand). The templates are not `.md`
or `.tex`, so `check_unsourced_numbers.py` does not scan them; the same rule is enforced by
construction instead: the builder raises on an unresolved placeholder, cross-checks every recomputed
value against `results/*.json` (accuracy and N exact; ECE, NLL and Brier within float32 storage
rounding, worst case printed in the report), and asserts each directional sentence in the prose
(`check_claims`). Two drafted sentences failed those assertions and were corrected before rendering.

`scripts/report_analysis.py` (POST-HOC DIAGNOSTIC, not a gate input) writes
`results/diagnostics/report_analysis.json` from saved predictions: validation slices, paired bootstrap
intervals, FP32 -> INT8 agreement, and temperature scaling fitted on the in-definition frame and scored
on VWW test. It reads no sealed split. Its frame rule is inlined (the `src.data.frames` import chain
needs polars) and checked against the recorded `frame_n`.

**Dependency note.** The document scripts need numpy, pyyaml and **matplotlib** (figures only). They
run on the host Python, outside `uv.lock`; nothing in `src/` imports matplotlib, so the locked training
environment is unchanged. Justification: figures for documents, not part of any measured pipeline.

**Findings the paper reports as post-hoc and descriptive (two seeds):** inside the in-definition frame
the C3 − C1 top-label ECE interval contains zero on both seeds; outside it, it does not; temperature
scaling fitted on the frame leaves C1's VWW top-label ECE at or below C3's. Invalidates: nothing.
