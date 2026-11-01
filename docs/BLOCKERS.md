# BLOCKERS

Escalations after a 3-strike repair failure (ROADMAP.md §1 step 6).

An entry is written when a task has failed three repair cycles. Write it, then move to an
independent task — never block the whole build on one stuck task.

## Entry template

```
## [date] <task id> — <one-line symptom>

**Exact failing command:**

**Full traceback / output:**

**Three hypotheses tried, and what each ruled out:**
1.
2.
3.

**Minimal reproducing snippet:**

**Resolved by decision (user, 2026-11-01): load evidence accepted, not fixed.** See
DECISIONS.md, "GPU-only determinism flags replace `enable_op_determinism`". The failures were at
process start, before any training step, so they are harness failures.

**Likely cause (user's reading, not confirmed by a test):** TF's default allocator takes most VRAM
per process, so concurrent TF processes on an 8 GB card shared with the Windows display cannot all
start. In these runs the checked process did have memory growth on and the load job was capped at
3 GB (from the second run on), so the exact mechanism remains open.

**Why not fixed:** the project never runs two GPU jobs at once, and changing the allocator would
mean rerunning the determinism checks. Revisit only if concurrency is ever needed.
