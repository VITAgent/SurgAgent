# Random and Majority Baselines

This document describes how the *Random* and *Majority* statistical baselines
that appear at the bottom of every per-task breakdown table are computed,
and where to find the code.

---

## Why these baselines exist

Surgical benchmark tasks have heavily skewed label distributions (e.g.\
phase recognition where one phase dominates the video, or action recognition
where most frames have no surgical action). Without a reference point,
reviewers cannot judge whether a model score of *X*% reflects genuine
recognition or just a slightly better label prior.

We report two uninformed reference points:

* **Random**: an uninformed sampler that knows the *label space* but nothing
  about the inputs.
* **Majority**: a deterministic emitter that always returns the GT mode for
  the given evaluation slice.

Both are passed through the **same** `dispatch_task_metrics` pipeline as the
model rows, so any apparent gap is comparable. Models that fail to beat
Majority on a column have learned no structure beyond the label prior on
that slice.

---

## Algorithm

### Random sampler (`gen_random`)

* **Phase recognition** — uniform 1 class per frame (over phase labels
  observed in the GT split).
* **Tool / Action / Triplet detection** (multi-label) — Bernoulli(p = 1/K)
  per class, where K is the number of distinct labels in the GT.
* **CVS / Skill assessment** (per-key dict) — per-key uniform sampling over
  the value space observed in the GT for that key.
* **Tool localization** — one box per frame; class drawn uniformly from
  observed instruments, coordinates uniform in the frame.

To suppress small-sample Monte-Carlo noise (e.g.\ HeiChole skill has only
12 episodes per sub-rubric), Random metrics are averaged across
**5 seeds** (`RANDOM_SEEDS = [42, 43, 44, 45, 46]`).

### Majority emitter (`gen_majority`)

Deterministic single pass:

* **Phase** — top-1 phase across the GT split.
* **Tool / Action / Triplet detection** — GT label-set mode (may be empty
  set if the empty answer is the most common GT).
* **CVS / Skill** — per-key mode of GT.
* **Tool localization** — one box per frame; class is the most-frequent
  instrument; coordinates are the GT-mean box for that instrument.

### Metric pipeline

After generating predictions, both baselines flow through:

```
benchmarks.evaluator.dispatch_task_metrics(task, predictions, gts)
```

— exactly the same function the model rows use. For label-set tasks
(`tool_detection`, `action_recognition`, `triplet_detection`), the
sentinel `<no_label>` class is automatically applied via
`EMPTY_AS_LABEL_TASKS` so that empty answers contribute as a class rather
than being dropped.

---

## How the tables differ in GT source

The **algorithm is identical across all three baseline appearances** in the
paper. The only difference is which GT subset the sampler / emitter is
evaluated against:

| Table | GT file | Notes |
|---|---|---|
| Main Stage~I (full test) | `data/<ds>/test/<task>.jsonl` | ~1k–40k episodes per (ds, task), low MC variance |
| Appendix Stage~I per-dataset breakdowns | `data/<ds>/test/<task>.jsonl` | Same full test as main |
| Appendix Stage~II hard breakdowns | `data/<ds>/test/<task>_hard.jsonl` | 50 episodes per (ds, task), hard subset only |

Because the hard subset is curated by *sample difficulty for the model
panel*, hard-subset Majority is often surprisingly strong on label-imbalanced
tasks: the hardest samples tend to cluster on a few dominant classes, and a
constant prediction on that majority class can reach high accuracy
(e.g.\ Phase Recognition GraSP Majority = 68%, Action Recognition micro-F1
Majority = 82%). This is a property of the curated hard subset, not a
defect in the baseline computation.

---

## Code

All three table builders share `scripts/build_c0_baselines.py`, which
defines `gen_random`, `gen_majority`, `load_gts`, `RANDOM_SEEDS`, and
`TASK_DATASETS`:

| Builder | What it produces | GT loader |
|---|---|---|
| `scripts/build_c0_full_suite_colored.py` | Main Stage~I summary table | `load_gts` (full test) |
| `scripts/build_c0_breakdown_tables.py` | Appendix Stage~I per-dataset breakdowns | `load_gts` (full test) |
| `scripts/build_c2_hard_breakdown_tables.py` | Appendix Stage~II hard breakdowns | `load_gts_hard` (defined inline; reads `<task>_hard.jsonl`) |

`load_gts_hard` in the third file is byte-for-byte identical to `load_gts`
in `build_c0_baselines.py` except for the filename suffix (`_hard.jsonl`
instead of `.jsonl`).

---

## How to regenerate

```bash
# Main Stage~I (full-test) table
python3 scripts/build_c0_full_suite_colored.py

# Stage~I per-dataset breakdown tables
python3 scripts/build_c0_breakdown_tables.py

# Stage~II hard per-dataset breakdown tables
python3 scripts/build_c2_hard_breakdown_tables.py
```

Each writes to `paper/tables/`. The baseline rows are recomputed from GT
on every run; no caching is required.

---

## Caveats for reviewers

1. **Hard-subset Majority may exceed model performance** on
   label-imbalanced tasks. We report it as a reference point, not a
   competitive baseline; failing to beat Majority on the hard subset
   means the model has not learned anything *beyond* the label prior on
   the most difficult samples.
2. **Random with N = 50 still has $\sim$3–5 pp Monte-Carlo noise** even
   with 5-seed averaging. Differences within that envelope between Random
   and a model row should not be interpreted.
3. **Same code path = comparable numbers.** Any model row and any baseline
   row in the same column were produced by the same `dispatch_task_metrics`
   call on the same GT, so they are directly comparable; a model row at
   X% means exactly what the Majority row at Y% means.
