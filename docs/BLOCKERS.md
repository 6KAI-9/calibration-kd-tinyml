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

**What human input is needed:**

**Independent task moved to instead:**
```

---

_No blockers recorded._
