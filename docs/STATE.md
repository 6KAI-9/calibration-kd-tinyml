# STATE — the ledger

The handoff contract between sessions. If this file does not fully describe where the build
is, it is wrong and fixing it is the next task. Append progress; never rewrite history.

---

## Current phase

**P1 — Baseline.** Closed by user decision — 11 of 14 tasks done; Gate 1 FAILED on record, no
`phase-1-green` tag (DECISIONS.md 2026-11-02). P0 **GREEN**, tagged `phase-0-green` at `28e7d5b`.

**2026-11-10 session (user-directed presentation push, DECISIONS.md 2026-11-10 entries).**
Presentation assets in `artifacts/presentation/` were done (deck, plots, numbers). Then: Teacher A
seed 1 trained on the presentation schedule (10 epochs, selected epoch 2) and evaluated; KD (2.6/2.7)
built and tested; focal loss and Teacher B selection built (2.4, 2.5 harness); a native-Windows
Streamlit demo in `demo/` (launch: `powershell -ExecutionPolicy Bypass -File demo\run.ps1`, assets
from `python scripts/build_demo_assets.py`). C1 (KD from Teacher A, τ=4 λ=0.5 PROVISIONAL, pre-sweep)
runs through `scripts/run_kd_chain.sh c1 teacher_a_s1_fp32`. Every presentation number is single-seed.
`make ci` now runs one pytest process per module (the single process exhausted WSL's 8 GB).
**Done tonight:** C1 trained (50 epochs at `72847a8`), exported and evaluated (results committed). Its
export first failed because inference loaded KDLoss; fixed at `7c6258d` (`src/models/io.py`), then the
remaining chain steps ran by hand, since the resume guard correctly refused after `src/` changed.
`make ci` exit 0 at `21566f4`. Demo: 5 models, latency benchmarked on Windows, screenshots and
`walkthrough.webm` in `artifacts/demo/`. **Overnight (detached, `artifacts/overnight.log`):** Teacher B
→ `make eval-teacher-b` → C3 chain → demo assets. After it: rerun `uv run --project demo python -m
demo.bench` on Windows (latency for the new models) and commit Teacher B / C3 results.
**Follow-up:** with the GPU visible, `tests/test_train.py` holds ~7 GB host RSS plus swap in `make ci`
(3.9 GB CPU-only); it passes but is near WSL's cap.
**Overnight done:** Teacher B (selected epoch 6; its lowest-ECE epoch missed the accuracy floor) and
C3 trained, exported and evaluated; results committed at `261a327`. Demo assets rebuilt with all 8
models (the first rebuild failed because the running Windows demo held the .tflite files open; stop the
demo before `build_demo_assets.py`). Demo redesign merged at `3e5f083`.
**STOP-AND-ASK pending (§17, "looks too good"):** C3's top-label ECE is far below C1's at no accuracy
cost (`results/c3_s1_*`). Same recipe, splits and manifest as C1; only the teacher/cache differ. Not to
be reported as a finding until the user decides how to check it (leak audit, seed 2).
**Leak audit (user chose option 1): AUDIT_OK** — `results/diagnostics/c3_leak_audit.{py,txt}`. Metrics
recomputed independently from saved predictions with manifest labels; both caches cover exactly the
training records; train/validation shards disjoint; no exact-duplicate images between training and
either eval set. The gap also holds on VWW test, which no selection step ever read. Descriptively,
Teacher B is underconfident and C3 is less overconfident than C1, consistent with softer KD targets.
Still one seed: no claim until seeds 2–3. The user decides whether C3 is presented.
**Demo (2026-11-11):** Option B design from the Figma file "Person detection demo, style options"
(midnight, electric cobalt, acid lime highlights; Geist bundled in `demo/static/fonts`), word pop-up
headline, random hero image per load, in-page pill navigation (Overview, Dataset, Models, Try it),
Try it takes one source at a time and its training check no longer boots WSL (`cfc2b8f`, `df136e3`).
Walkthrough video re-recorded (`artifacts/demo/video/walkthrough.webm`); presentation brief at
`artifacts/demo/brief.md` (generated from results, includes C3 and the audit). For the talk, open
http://localhost:8501 in a normal browser: an automation-controlled window swallows file dialogs.
**Seed 2 (2026-11-11, `artifacts/seed2.log`):** Teacher A s2, Teacher B s2 (selected against
Teacher A s2), C1 s2 and C3 s2 trained, exported and evaluated; all trained at `5472ff3`. C3 s2 stopped
when the WSL VM shut down after its epoch-25 checkpoint (no error in the log, Windows low on memory);
it resumed from that checkpoint through `run_kd_chain.sh` (spot check and KD determinism check
re-passed) and the chain exited 0. Baseline s2 deliberately not run: not part of the KD grid, and it
would have overrun the hard stop. Wrap-up done: `feat/kd-demo` merged (seed ranges, cache-mismatch
script; its 13 tests and the 33 demo tests pass); `scripts/measure_cache_mismatch.py` run on all four
teachers (`results/diagnostics/cache_mismatch_*.json`); demo assets rebuilt (Models page shows the
range columns, `artifacts/demo/screens/models_seed_ranges.png`); brief regenerated with a seed-2
section. C3 vs C1 calibration direction repeated on seed 2 (descriptive, two seeds). Full `make ci` re-run on 2026-12-01 at `37839af` (paper branch merged into `main`): exit 0, coverage 84 %, training determinism check byte-identical across 3 runs.
**Documents (2026-11-12):** paper and project report generated by `scripts/build_report.py` (after `report_analysis.py` and `report_figures.py`) into `artifacts/report/{paper,project_report,full_paper}.pdf` (full_paper: single-column long edition; extra figures from `scripts/report_figures_extra.py`); templates in `paper/templates/`, ADR 2026-11-12. Post-hoc analysis in `results/diagnostics/report_analysis.json`. Rerun all three after any result changes. Not committed yet.
**Next:** the user decides whether C3 is presented. After the presentation: 2.8 τ/λ sweep on C1 by
validation NLL, seeds 2–3, the single-view cache mismatch, teachers on the paper recipe or an ADR.
Paper work after the presentation: 2.8 sweep (τ/λ are provisional), seeds 2–3, the single-view cache
mismatch measurement, rerun teachers on the paper recipe or record why not.
Decided (DECISIONS.md 2026-11-02, Gate 2 entry): 2.1 closed, no subsampling within the frame; spikes
1.6b and 1.6c stay, non-blocking; top-label adaptive ECE for selection. **Before 1.6c or any teacher
ECE is read:** measure ECE's bootstrap noise on the in-definition frame and fix Gate 2's floor.
**Open for the user, after the presentation:** pre-register P5 test reporting as two results, full
test and an in-definition slice, while test is still sealed. Test carries the same "person anywhere"
labels as validation, so a full-test "clean" number would still contain this shift.

**Gate 1 FAILED, first run, at `d97ea95`.** `make p1-gate` exit 2: only the FP32 VWW floor fails, by less than its
sampling error; INT8 drop and size pass. Numbers: `results/baseline_s1_*.json`. A second failure
is a §17 stop-and-ask.
Diagnosis (read-only; scripts and outputs in `artifacts/gate1_diag/`, gitignored, not results):
- Not channel order (swapping lowers accuracy) and not an inference-mode or INT8 fault.
- Errors are mostly missed persons, and recall falls with person size on VWW and with the
  distance tag on WV validation. Likeliest cause is §15 loop-back item 1: `train_quality` excludes
  persons under 5% of the image (arXiv:2405.00892), VWW counts them above 0.5%.
- Not fully explained: near-tagged validation recall also trails training-frame recall, and
  positives with no distance tag have very low recall, cause unknown.
- For P2/P3 if this holds: τ/λ selection and Teacher B selection read validation NLL and ECE, which
  include this shift, not only calibration.

**Determinism flags accepted (user, DECISIONS.md 2026-11-01).**

**P2 teacher plan decided (DECISIONS.md 2026-11-02):** teachers train without the determinism
flags; hashed checkpoints and logit cache are the boundary. 2.2 must add a deliberate way to run
without the flags; `python -m src.throughput` still stalls on its ResNet-50 stage until then.

**While any training run is active:** do not modify this checkout. Parallel work goes in
`../ckd-worktree`, CPU-only. No run is active now.

**COCO fetch complete 2026-11-01 14:25 UTC:** `val2014.zip` at full size, `SHA256SUMS` written,
`testzip` clean, every manifest image present. No fetch is running; the TF rule is inactive.

**Seal is default-deny (user, DECISIONS.md 2026-11-01):** `wv_test*` raises from every caller
until the P5 commit tagged `shift-unsealed` sets `sealing.SHIFT_UNSEALED`. P1 records Wake Vision
validation, not test.
**Minival checks done** (DECISIONS.md 2026-10-29): minival ⊂ val2014; 6 Flickr overlaps with
the frame (excluded); 3 with WV validation + 8 with WV test flagged for the user.
**Gate 1 = sanity gate, floor only** (DECISIONS.md 2026-10-29, Gate 1 anchor): no minival
reference figure exists and the MLPerf checkpoint trained on COCO2014 val. Before Gate 1:
Flickr-id overlap between the training frame and minival → exclude from minival, report N.
Load TDD first.
**Open for P2 (before 2.6), from the augmentation ADR:** cached teacher logits are per image,
not per crop — accept and document the KD view mismatch, or cache K fixed crops per image.
**Manifest hash-locked 2026-10-29:** `manifests/splits_v1.json` must never change again.
Follow-up (minor, phase-end review): `frame_check.shard_homogeneity` raises a bare
ZeroDivisionError if every label is the -1 sentinel.

**Carried into P1 (user decisions, DECISIONS.md 2026-10-29):** task 1.1's loader rejects any
`person` label not in {0, 1}; the one unlabelled test record stays in the manifest and is
filtered at evaluation time with a logged count (test N = 55,762). Restricted-metric list
frozen: Age: Older, Age: Young, Depiction: Person (`RESTRICTED_SLICES`). Paper limitation
(6.2): `train_quality` has no subgroup tags, so the training frame's subgroup
representativeness cannot be checked. Check-only probe (`manifests/probe_v1.json`, parts 10
and 20) is never training data.

**Fetch:** `bash scripts/fetch_shards.sh` from the repo root in WSL (resumable, SHA-verified,
re-run safe; never two copies at once). Rate log: `bash scripts/log_fetch_rate.sh`.
Drop-hardened: stall abort (<1 KB/s for 60 s), partials kept on INCOMPLETE, oversized or
bad-checksum files deleted (3 BAD verdicts → GAVE UP), retry passes over failures only,
outer rounds every 300 s until clean, timestamped outcomes (`tests/test_fetch_shards.py`).
**Fetch complete 2026-10-29 13:34 UTC:** all 103 shards verified (validation 11, test 32,
train_quality parts 0–1 60). No fetch is running; the TF-during-download rule is inactive.

**Data on disk (WSL):** `~/data/wake_vision_hf/data/*.parquet`, SHA-256-verified per shard
against the Hugging Face LFS ids. Frame and link cap: DECISIONS.md "CORRECTION" entry.

**Blocked on:** nothing. `make` is installed in WSL (`/usr/bin/make`, checked 2026-10-29).

**Environment rule:** never run TensorFlow while the dataset fetch runs — serialise them
(WSL capped at 8 GB RAM / 8 GB swap, DECISIONS.md).

**How to run anything:** inside WSL, from the repo root, `source scripts/env.sh` first. It
selects the venv on ext4 and carries the TF 2.21 cuSOLVER workaround (DECISIONS.md).
From Windows, call `wsl` from PowerShell; Git Bash rewrites `/mnt/c/...` paths.

**Deliberate resequence (§3 sequence rule; P3 has NOT started).** While the dataset download
blocks the rest of P0, work that needs neither data nor TensorFlow is pulled forward:
3.4 `ece.py`, 3.5 `proper_scores.py`, 3.6 `risk_coverage.py`, temperature scaling from 3.7
(MC Dropout stays at P3), 5.3 `collect_results.py` against synthetic results JSON, and the
§13.3 ECE regression fixture. Task IDs keep their phase. P3's gate still needs the evidential
loss, the trained INT8 diagnostic (3.10) and the rest — none of this makes P3 green. The
§13.4 100% coverage floor on `src/metrics/` applies from now.

**Gate 3 instrumentation ready (resequenced, numpy):** `src/metrics/evidence.py` — collapse
count (Σe ≤ 1e-6) and S P10/P50/P90 by correctness, required in results for evidential
FP32 / boundary_int8. P3's training loop (3.3) must call it per epoch on validation.

**TF-during-download rule stands:** proposal conditions not met (WSL cap is 8 GB, not 6; the
download runs inside Claude Code). `src/losses` waits on the user's call.

**Open decision carried forward:** §5.2 is two decisions. The **download** frame is DECIDED —
`validation` + `test` in full, `train_quality` parts 0–1 (104,020 examples). The **training**
half is deferred to P2 and stays `subsample: null` (no subsampling within the frame); the
agent must not decide that one alone (§17).

---

## Sequence position

```
P0  ██████████  17/17 — phase-0-green
P1  ████████░░  11/14 tasks — closed by user decision, Gate 1 FAILED on record
P2  ████░░░░░░  2.1, 2.2, 2.2b, 2.4, 2.6, 2.7 done; 2.3/2.5 seed 1 only; 2.8, 2.9 open
P3  ░░░░░░░░░░  blocked by P2
P4  ░░░░░░░░░░  blocked by P3
P5  ░░░░░░░░░░  blocked by P4
P6  ░░░░░░░░░░  blocked by P5
```

Positions, not dates. A gap in activity pauses the sequence (§3).

---

## §0 Environment — fill during bootstrap

| Item | Value |
| --- | --- |
| TF version | 2.21.0 (Keras 3.15.1), `tensorflow[and-cuda]`, locked in `uv.lock` |
| CUDA / cuDNN | CUDA 12.5.1 (TF build) / cuDNN 9 (`nvidia-cudnn-cu12` 9.27.0.42); driver 592.82 |
| GPU / VRAM | NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB |
| OS | Windows 11 host (device `kaustav-c`); runs in WSL2 Ubuntu 26.04.1, kernel 6.18.33.2-microsoft-standard-WSL2 |
| Python | 3.12.16 (uv-managed in WSL) |
| Determinism check | `python scripts/verify_determinism.py` exit 0 on GPU:0 at `6d59ba9` |

A calibration result that cannot be tied to a stack is not a result.

---

## §0.1 Skills — installed vs named

ROADMAP.md §22 names skills that may not exist in this environment. Record substitutions here
as they are discovered.

| Named in §22 | Installed? | Substitution used |
| --- | --- | --- |
| TDD | no skill named exactly "TDD" | `superpowers:test-driven-development` (loaded from 0.4 on) |
| `engineering:debug` | yes | — |
| `engineering:code-review` | yes | — |
| `engineering:testing-strategy` | yes | — |
| `data:data-visualization` | yes | — |

---

## Task checkboxes — P0

- [x] 0.1 `git init`, first commit — `52ae409`
- [x] 0.2 `CLAUDE.md` present and current — checked against §3/§5, no edit
- [x] 0.3 `uv` env, TF installed, GPU visible — `fb3abbf`
- [x] 0.4 `scripts/verify_determinism.py` written, fails, then passes — `6d59ba9`
- [x] 0.5 Environment recorded in §0 above
- [x] 0.6 `configs/experiment_schema.yaml` — full schema per ROADMAP §8.2, every key present
- [x] 0.6b Fetch `validation` + `test` parquet shards from Hugging Face (§6.0) — 43 shards,
      19.67 GiB — size + SHA-256 verified per shard
- [x] 0.6c Fetch `train_quality` parts 0–1 (60 shards, 27.89 GiB) — `~/data/fetch.log`
      2026-10-29 13:34:14 +0000 `=== finished: every shard verified`; 103/103 shards of
      `hf_shards_v1.tsv` on disk at listed size
- [x] 0.7 `scripts/build_manifest.py` → `manifests/splits_v1.json`, parquet-shard layout,
      with shard list + checksums in the provenance block — rebuilt from all 103 shards,
      `tests/test_manifest_splits.py` green (split sizes vs §6.1/§5.2, provenance == shard
      list). **Not hash-locked** (user, subgroup ADR) — locking is 0.8.
- [x] 0.7b Frame check: person fraction and subgroup-tag rates of `train_quality` parts 0–1
      vs `validation`, to rule out an ordering artefact in the mirror (DECISIONS.md CORRECTION)
      — `scripts/frame_check.py` → `artifacts/frame_check.json`; person + depiction homogeneous
      across the 60 shards (α 0.01 pre-declared). Subgroup-tag half impossible: the frame has
      no fine-grained tags. Two limits recorded for the user (DECISIONS.md 2026-10-29).
- [x] 0.8 SHA-256 computed and hardcoded into the schema — `run.manifest_sha256`,
      `tests/test_manifest_hash.py` (hash computed from the file bytes in the test)
- [x] 0.9 `src/data/sealing.py` + `test_sealing_raises`
- [x] 0.10 `scripts/audit_subgroups.py` → counts reproduce ROADMAP §21 exactly — both
      columns audited; gender/age/lighting exact, distance/depiction measured-operative per
      the subgroup ADR. §12.4.3 list recomputed (`restricted_slices`). **User review open:**
      test column, one unlabelled test record, Depiction: Person near the line
      (DECISIONS.md 2026-10-29).
- [x] 0.11 `test_split_arithmetic` — lighting slices sum to 18,582 — validation
- [x] 0.12 `src/models/evidential_head.py` — ReLU evidence, both export variants
- [x] 0.13 `scripts/test_tflite_ops.py` on an **untrained** model, both variants
- [x] 0.14 Gate 0 run, exit 0, tagged `phase-0-green` — `make p0` exit 0 at `28e7d5b`

**Gate 0 command:** `make p0`

---

## Task checkboxes — P1

- [x] 1.1 `src/data/loader.py` — manifest-only, no globbing — `tests/test_loader.py`:
      hash-checked manifest, {0,1} labels enforced, -1 test record filtered only at
      evaluation (N = 55,762, logged), sealed splits raise from train path, 96/224
      preprocessing byte-deterministic, seeded two-level order (DECISIONS.md loader entry)
- [x] 1.2 `src/data/augment.py` — flip + random resized crop, nothing else — per-axis
      kept fraction U(0.9, 1.0) matching the MLPerf VWW reference's zoom-in (user rule:
      match it if milder than 0.5–1.0); stateless seeds, label-independent, train split
      only (`tests/test_augment.py`; DECISIONS.md augmentation entry)
- [x] 1.3 `scripts/dump_batch.py` → `artifacts/batch_s42.npz`, `test_pixel_range` — real
      loader + augmentation at seed 42, student res from config, range guard raises on
      any pixel outside [-1, 1] or non-finite; provenance in the npz (gitignored artifact)
- [x] 1.3b **End-to-end determinism against the real loader** — byte-identical augmented
      batches at a fixed seed (§13.2): `scripts/verify_pipeline_determinism.py`, 30 batches
      of 64 (crosses a shard boundary) hashed in two fresh processes differing in TF /
      `tf.data` thread pools and `PYTHONHASHSEED`; in `make determinism` and `make ci`.
- [x] 1.4 `src/models/student.py` — MobileNetV1 ×0.25, 96×96 — port of the MLPerf VWW
      reference as it actually trained (depthwise kernels glorot, no L2); param count
      matches a hand-derived count; seeded initial weights byte-identical (§13.2)
- [x] 1.5 `src/train.py` — config-driven, no hardcoded hyperparameters — `5cec5e7`;
      `tests/test_train.py` red (ImportError, module absent) → green; schema `train`
      section = MLPerf VWW recipe; seeded run ⇒ byte-identical trained weights
- [x] 1.6 FP32 baseline trained on `train_quality` — full recipe, trained at `6536471`, last-epoch
      weights kept (no checkpoint selection); history in `artifacts/baseline_s1_fp32.history.json`
- [ ] 1.6b **Spike:** evidential student, hard labels only (no KD), same pipeline, one seed —
      accuracy, ECE, S̄, collapse counts (DECISIONS.md 2026-10-29 roadmap amendments)
- [ ] 1.6c **Spike (throwaway, never reported):** 20k-image subset, one seed, few epochs,
      quick CE + focal teachers, KD, ECE — does the teacher axis show any signal?
- [x] 1.7 `src/quant/export.py` + `rep_dataset.py` — clean rep, 300 samples — `58705ce`;
      red (ImportError) → green; fixed `rep_seed`, `int8` name for softmax, cleanrep kept
      in validation metrics (DECISIONS.md 2026-10-31, flagged for the user)
- [x] 1.8 INT8 PTQ, size and arena measured, `test_model_size` — `c2d07b5`; each arena attempt
      runs in a child process because TFLM can crash (DECISIONS.md 2026-11-01)
- [x] 1.8b VWW test set: COCO2014 minival ids + the 0.5%-area person rule (arXiv:1906.05721,
      `tensorflow/models@feec308`) — download in flight, then build + manifest; check
      minival ⊂ val2014; exclude Flickr-id overlap with the training frame, report count
      *Partial:* `scripts/build_vww_manifest.py` → `manifests/vww_minival_v1.json` built and
      tested (minival ⊂ val2014 confirmed; frame overlap excluded and listed). Closed 2026-11-01:
      `val2014.zip` fetched, SHA-256 in `~/data/coco2014/SHA256SUMS`, `testzip` clean, every
      manifest image present under the `val2014/` prefix.
- [x] 1.9 Evaluated on **VWW test** (gated) and **Wake Vision validation** (recorded) — both
      artifacts, `results/baseline_s1_*.json`, at `d97ea95`
- [ ] 1.10 Gate 1 run, exit 0, tagged `phase-1-green` — **not met:** first run exit 2. P1 closed by
      user decision, not by this task (DECISIONS.md 2026-11-02)

**Gate 1 command:** `make p1-gate`
**Gate 1 is the gate everything rests on. Nothing novel starts until it passes.**

---

## Task checkboxes — P2

- [x] 2.1 §5.2 subsample decision recorded in `DECISIONS.md` — no subsampling within the frame
      (DECISIONS.md 2026-11-02, Gate 2 entry)
- [x] 2.2 `src/models/teachers.py` — ResNet-50, gradient accumulation to effective batch ≥128;
      tested opt-out from the determinism flags that cannot reach student training
      (`test_teacher_flag_opt_out`); `teacher.seeds` in `configs/experiment_schema.yaml`
- [x] 2.2b In-definition validation frame in `src/`, moved from `scripts/gate1_diagnostics.py`,
      before any selection reads it; 2.3, 2.5, 2.8 and Gate 2 select on it (DECISIONS.md 2026-11-02)
- [ ] 2.3 *Partial: seed 1 trained on the presentation schedule, selected epoch 2, results committed.*
      3 Teacher A trained (standard CE), seeds 1–3, each keeping its **best validation accuracy**
      checkpoint online, with selection state surviving a resume; **re-estimate P2 compute from the
      first real teacher's epoch time**
- [x] 2.4 `src/losses/focal.py` (label smoothing is out of the grid — ablation only)
- [ ] 2.5 *Partial: harness + selection built and tested; seed 1 is the overnight stretch.*
      3 Teacher B (**focal**) trained, seeds 1–3, each after its matched A seed; **lowest validation
      adaptive-ECE** within 1.0% of that A seed's selected accuracy, online
- [x] 2.6 One logit cache per teacher, checkpoint and cache hashed; `test_logit_cache` (100-sample
      spot check vs live forward pass); `test_logit_cache_hash`: a KD student refuses a mismatch
- [x] 2.7 `src/losses/kd.py` — softmax KD
- [ ] 2.8 τ ∈ {2,4} × λ_kd ∈ {0.5,0.7} swept on clean validation, **C1 only, student seed 1 from
      Teacher A seed 1, selected on
      validation NLL (never ECE)**, then fixed across all four cells
- [ ] 2.9 Gate 2 run, exit 0, tagged `phase-2-green`

**Gate 2 command:** `make p2-gate`

---

## Task checkboxes — P3

- [ ] 3.1 `src/losses/edl.py` — from a tested reference implementation, not from the paper
- [ ] 3.2 §9.4 loss wired; `target: expected_probability` enforced, feature-level path absent
- [ ] 3.3 Per-epoch logging of S̄ on correct and S̄ on incorrect predictions
- [x] 3.4 `src/metrics/ece.py` — equal-width 10/15/20 + adaptive 15 — resequenced, green
- [x] 3.5 `src/metrics/proper_scores.py` — NLL, Brier — resequenced, green
- [x] 3.6 `src/metrics/risk_coverage.py` — curve + AURC — resequenced, green
- [ ] 3.7 `src/metrics/baselines.py` — temperature scaling, MC Dropout N=30
      *Partial:* temperature scaling done (numpy bisection); MC Dropout stays at P3.
- [ ] 3.8 Property tests per ROADMAP §13.2
- [ ] 3.9 `src/metrics/` coverage at 100%
- [ ] 3.10 **Trained** range diagnostic: ΔECE between `full_int8` and `boundary_int8`
- [ ] 3.11 Gate 3 run, exit 0, tagged `phase-3-green`

**Gate 3 command:** `make p3-gate`

---

## Task checkboxes — P4

- [ ] 4.1 `src/sweep.py` — 4 cells × 3 seeds, paired with teacher seeds, config-driven
- [ ] 4.2 Three TFLite exports per checkpoint (`full_int8_cleanrep`,
      `boundary_int8_cleanrep`, `boundary_int8_shiftrep`)
- [ ] 4.3 `shiftrep` indices recorded and excluded from clean-val metrics; `test_rep_disjoint`
- [ ] 4.4 All runs land in `results/*.json` with commit SHAs
- [ ] 4.5 **Paper Sections 1–3 drafted while the sweep runs**
- [ ] 4.6 Gate run, exit 0, tagged `phase-4-green`

**Sealed splits remain closed through P4.**

---

## Task checkboxes — P5

- [ ] 5.1 Unseal once: set `sealing.SHIFT_UNSEALED`, update `test_the_seal_is_closed_until_the_p5_commit`;
      commit tagged `shift-unsealed`
- [ ] 5.2 `src/evaluate.py` across all FP32 and INT8 artifacts
- [ ] 5.3 `scripts/collect_results.py` → Tables 1, 2, 3, zero hand-typed metrics
      *Resequenced:* collector + results schema (`src/results.py`) green against synthetic
      results JSON; rerun on real results at P5.
- [ ] 5.4 Per-axis deltas only; N printed in every header
- [ ] 5.5 Restricted metrics applied to Age: Older and Age: Young
- [ ] 5.6 Gate 4 run, exit 0, tagged `phase-5-green`

---

## Task checkboxes — P6

- [ ] 6.1 Reliability diagrams and risk–coverage curves, ±1 std bands
- [ ] 6.2 Discussion and limitations, including the §9.5 framing sentence
- [ ] 6.3 Definition of done (§23) walked end to end

---

## Last fully green commit

`28e7d5b` — `make p0` exit 0 and `make ci` exit 0 (2026-10-29).

---

## Latest gate evidence

- `make ci` → exit 0 with task 1.7 applied, committed as `58705ce` (2026-10-31).
- `make ci` → exit 0 with task 1.5's change applied, committed as `5cec5e7` (2026-10-31).

- `make p0` → exit 0 against `28e7d5b` (2026-10-29): Gate 0 pytest set + `verify_determinism.py`
  ("OK: 13 weight tensors byte-identical after 2 steps at seed 42"). Tag `phase-0-green`.
- `make ci` → exit 0 against `28e7d5b`: ruff, ruff format, mypy --strict, full pytest, 100%
  `src/metrics` coverage, unsourced-number check, determinism.
- Phase-end `engineering:code-review` run: no critical issues; one minor follow-up (above).

Every entry here is a gate command, its exit code, and the commit SHA it ran against.
Nothing else counts as evidence.
