# CLAUDE.md — calibration-kd-tinyml operating instructions

**Full spec:** `docs/ROADMAP.md` (24 sections, the actual build contract). This file is the
distillation §0.2 requires — commands, conventions, invariants — kept short so it loads into
every session's context. When this file and ROADMAP.md disagree, ROADMAP.md wins; fix this
file. When ROADMAP.md and a cited primary source disagree, the source wins — record the
divergence in `docs/DECISIONS.md` and correct ROADMAP.md in the same commit.

## What this is

A tiny person-detection model that reports honest confidence in one forward pass.
Distillation is established for transferring accuracy; whether it transfers **calibration**
is not, and whether that survives INT8 quantization is essentially unmeasured. This project
measures calibration through distillation, through quantization, and under deployment shift,
with **the deployed INT8 artifact as the unit of analysis** (§4). DL course project + paper,
VIT-AP, solo.

**The contribution is a measurement, not a method.** Never write it up as a novel
architecture.

## Binding constraints (ROADMAP.md §3)

- **The build runs on an Active Development Sequence, not the calendar.** "P3" is a position
  in the build order, never a date. A gap in activity **pauses** the sequence; it does not
  fast-forward it. Never compute how far behind the build is from elapsed wall time, never
  propose a scope cut on that basis, never log a time-based cut question. §16's cut order and
  its **never-cut three** — shift evaluation, INT8 comparison, `full_int8` variant — stand on
  their own. The course deadline sits outside the sequence and is not a planning input.
- Report progress as **tasks completed within the current phase**, and as what is green and
  reproduced.
- **8 GB VRAM, single GPU.** Gradient accumulation for teachers. No multi-GPU assumptions.
- **Solo build.** A stuck task blocks everything, which is why §1 caps repair at three cycles.
- The paper starts at P4, in parallel with the sweep. Not after it.

## Scope — locked decisions (ROADMAP.md §5). Relitigating any of these needs an ADR.

- **TensorFlow / Keras end to end.** No PyTorch, no ONNX, no ExecuTorch. PT2E uses a
  different quantization scheme and breaks the MLPerf Tiny anchor Gate 1 depends on.
- **Student MobileNetV1 ×0.25 @ 96×96. Teacher ResNet-50 @ 224×224.**
- **Train on Wake Vision `train_quality`** (6.8% label error) — frame: parts 0–1 of the
  Hugging Face mirror, 104,020 images (§5.2; full split never required by Gate 1). **`train_large` is banned**
  (15.2%) — label noise corrupts a calibration measurement far worse than an accuracy one.
- **Gate 1 is anchored on the VWW test set**, because no published MobileNetV1 ×0.25 number
  exists for Wake Vision. The Wake Vision **validation** number is recorded, not gated, on
  first run; `test` stays sealed until P5.
- **Evidence activation is ReLU.** Not softplus, not exp — ReLU is piecewise linear and
  quantizes cleanly, removing most of the INT8 lookup-table hazard before engineering.
- **Both INT8 head variants ship.** `full_int8` (whole head quantized — the honest deployed
  artifact) and `boundary_int8` (graph terminates at evidence, α/S in float32 on host). Their
  gap is Table 2. **Never drop `full_int8` as an optimization** — doing so silently narrows
  the project's claim to a question nobody asked.
- **KD for evidential cells targets `p̂ = α/S`. Feature-level distillation is banned** — it
  severs the output distribution from the transfer path, and that is where calibration
  lives. Substituting it to fix instability requires an ADR.
- **All four grid cells are distilled.** There is no non-KD arm.
- **Teacher B is focal loss.** Label smoothing is out of the grid (at most an ablation).
- **3 teachers per objective, paired with student seeds.** Student seed s distils from teacher seed
  s, so seed spread covers teacher-instance variance. 4 cells × 3 seeds; 2 teacher seeds is the
  floor, where teacher-axis claims are descriptive only (DECISIONS.md 2026-11-02). The axis is a
  "calibration-aware recipe" vs standard CE: never attribute a gap to focal loss alone.
- **Selection frame: negatives + near/medium-tagged positives of validation** for τ/λ, teacher
  checkpoints and Gate 2; full validation and far are reported as shift (DECISIONS.md 2026-11-02).
- **τ and λ_kd are chosen once, on C1, by validation NLL (never ECE)**, then fixed across
  all four cells. Per-cell tuning confounds the teacher axis with temperature.
- **No pre-declared target.** No ">90% accuracy", no ">2 point ECE gain". A negative result
  is a result (§19.4).
- Say "**calibration transfer means transferring the teacher's sharpness profile**," never
  "transferring the teacher's uncertainty" — softmax teachers have no evidence to transfer
  (§9.5). Full refusal list: §20.

## The execution loop (ROADMAP.md §1)

Task-granular, not phase-granular:

1. Read `docs/STATE.md` → select the next unblocked task.
2. **Write the acceptance test first. Watch it fail.** A task without a failing test is a
   wish, not a task.
3. Implement — typed, docstringed, **under 400 lines per module**.
4. Run the task's *exact* gate command. Capture stdout/stderr/exit code. Exit code 0 or it failed.
5. **PASS** → conventional commit → update `docs/STATE.md` and the phase checkbox. All phase
   tasks green → run the phase gate → `git tag -a phase-N-green -m "<gate command> exit 0"`.
6. **FAIL** → diagnose, add a minimal reproducing test, patch, rerun. **Max 3 cycles.** On the
   2nd failure load `engineering:debug` before attempting the 3rd. On the 3rd: STOP, write
   `docs/BLOCKERS.md` (exact failing command, full traceback, three hypotheses tried, minimal
   repro, what human input is needed), move to an independent task.

**One phase per session.** `docs/STATE.md` is the handoff contract — if it doesn't fully
describe where you are, it's wrong.

## Forbidden actions (ROADMAP.md §1.1) — non-negotiable

- Never weaken, skip, `xfail`, comment out, or narrow a failing test to make a suite pass.
- Never mock, stub, or patch the unit actually under test.
- Never hardcode an expected value copied from a possibly-wrong program output — derive it
  independently or hand-compute it.
- **Never hand-write a metric into any document.** Numbers enter `docs/` and `paper/` only by
  programmatic copy from `results/*.json` (§12.7). CI greps for unsourced numerics. This rule
  exists because the project was nearly started on three fabricated accuracy figures (§2.3).
- **Never cite a reference number from memory.** §21 or the primary source, nothing else.
- **Never touch a sealed split.** `wv_test` and `wv_test_*` are sealed until P5; the loader
  raises from every caller until `SHIFT_UNSEALED` is set, which only the P5 commit tagged
  `shift-unsealed` does. Do not add any other way to open it.
- Never modify `manifests/splits_v1.json` after its hash is committed.
- Never select Teacher B on accuracy — **strictly on validation adaptive-ECE**, within 1.0% of the
  matched Teacher A seed. Teacher A, the control, is selected on best validation accuracy (§15 Gate 2).
  Doing it by habit destroys the grid's horizontal axis.
- Never report a calibration delta without its seed spread beside it.
- Never pool shift deltas across subgroup axes — they slice different populations (§12.4).
- Never `git commit --no-verify`. Never force-push `main`.
- Never add a dependency without a one-line justification in `docs/DECISIONS.md`.
- Never declare a phase green without exit code 0 in the session transcript.
- Never let a `TODO`, `FIXME`, `pass  # implement later`, or `raise NotImplementedError`
  survive into a phase-green tag.

## Testing invariants (ROADMAP.md §13)

- Every row of the behavioural matrix (§13.1) is an automated test.
- Property tests (`hypothesis`): `S = Σα ≥ K` always; `p̂` sums to 1; every ECE variant in
  `[0,1]`; risk–coverage: cumulative errors non-decreasing, risk ∈ [0,1], full-coverage risk =
  error rate, excess AURC ≥ 0 (risk itself is not monotone); quantization never mutates the
  stored raw prediction; fixed seed ⇒ byte-identical batch and initial weights.
- Regression gates: INT8 size ≤ 325 KB; a fixture predictor's ECE stable to 1e-6 (guards
  against a refactor silently rewriting history); determinism check exits 0.
- **Every new training configuration passes `scripts/verify_training_determinism.py` before
  its first real run**, as part of that task's acceptance test (§13.6): `enable_op_determinism`
  is gone, and this check replaces its guard. Teachers are exempt: they train without the flags,
  and their hashed checkpoints and logit cache are the reproducibility boundary.
- Coverage floor: **100% on `src/metrics/`** or the build fails — a bug there doesn't crash,
  it produces a wrong paper. 90% on `src/losses/`, 70% elsewhere.
- Full gate: `make ci` = `ruff check` → `ruff format --check` → `mypy src/metrics src/losses`
  → `pytest -q --cov` → the determinism scripts. Nothing merges to `main` red.

## Key commands (wired during P0 — not present at bootstrap)

`make setup` · `make manifest` · `make audit-subgroups` · `make p0` · `make p1-gate` ·
`make p2-gate` · `make p3-gate` · `make p4-gate` · `make p5-gate` · `make tables` · `make ci`

## Conventions

- **While a training run is active, do not modify the main checkout.** Parallel work goes in a
  separate git worktree (e.g. `../ckd-worktree`) and is CPU-only, with no TensorFlow on the GPU. A
  change under `src/`, `configs/` or the lockfile breaks resume.

- Python 3.12, `uv` + `pyproject.toml` + `uv.lock`. Polars for tabular; Pandas only at
  boundaries.
- Files under **400 lines**; split by responsibility when a module crosses it.
- One commit per green task. Conventional commits: `feat:`, `fix:`, `test:`, `docs:`,
  `perf:`, `refactor:`, `chore:`.
- Tag every phase gate: `git tag -a phase-N-green -m "<gate command> exit 0"`.
- Artifact naming: `{cell}_{seed}_{precision}_{rep}.{ext}` (§8.1). Every `results/*.json`
  carries cell, seed, precision, rep source, manifest SHA, **git commit SHA**, TF version.
  A result without a commit SHA is not a result.
- `ruff` lint+format. `mypy --strict` on `src/metrics/` and `src/losses/` only.

## Decision authority and freeze (ROADMAP.md §17)

Conventions that don't change what is measured (metric forms, tie-breaks, formatting,
tooling): decide, write the ADR, flag it in the summary — don't stop. No new harness,
schema or test-tooling features unless the next training run needs them.

## Stop and ask (ROADMAP.md §17)

Gate 1 fails twice · teachers indistinguishable after a full sweep · evidence collapse
persists after both loop-backs · any §5 locked value would need to change · the §5.2
subsample decision (**the agent must not pick this alone**) · a §21 reference figure doesn't
reproduce · **any result that looks too good** — a large ECE gain at no accuracy cost is more
likely a train/eval leak than a finding.

## Where to look for more

- `docs/ROADMAP.md` — the full 24-section build contract (this file is its distillation)
- `docs/STATE.md` — current phase, task checkboxes, last green commit SHA, next action
- `docs/DECISIONS.md` — append-only ADR log
- `docs/BLOCKERS.md` — escalations after a 3-strike repair failure
- `IDEAS.md` — out-of-scope ideas, recorded so they stop occupying attention
- Repo layout: §8. Reference values: §21. Reviewer Q&A: §19.

## Tools and skills (ROADMAP.md §22)

- **Load the skill before the work, not after.** If an installed skill covers the task,
  invoke it first and let its checklist become the task's todo list. Say which one and why.
  A skill recalled from memory is not the skill.
- **TDD is not optional and not conditional.** It is step 2 of the execution loop; load the
  TDD skill rather than approximating it.
- **Skill scheduling is §22, a phase→skill table, not a standing instruction.**
  `engineering:code-review` runs at **phase end**. Per-task runs spend the §1.2 context
  budget and find nothing more.
- **Do not refactor, restructure, or tidy outside the current task.** If it needs doing it is
  the next task and goes in `docs/STATE.md`. §18 names scope creep as a top risk, and an
  unprompted refactor is scope creep that arrives already committed.
- Skills §22 names may not be installed here. Use the nearest installed equivalent and record
  the substitution in `docs/STATE.md`.
