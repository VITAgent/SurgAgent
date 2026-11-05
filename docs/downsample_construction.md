# Downsample Dataset Construction

This document describes how the `*_downsample.jsonl` evaluation files are built from the full test sets.

## Overview

Many test sets in SurgAgentGym contain tens of thousands of frames per dataset, making full evaluation prohibitively expensive for large vision-language models. The downsample files provide a fixed, reproducible subset that covers all videos and label classes while keeping total inference cost tractable.

**Script:** `scripts/build_downsample_jsonl.py`

Run from the repository root:

```bash
python3 scripts/build_downsample_jsonl.py
```

The script automatically discovers all `test/{task}.jsonl` files under `data/`, applies the appropriate sampling strategy per dataset/task, and writes `test/{task}_downsample.jsonl` alongside the originals.

---

## Sampling Strategy

For each dataset/task pair a **coefficient** `coef` is defined. The target sample count is:

```
target = min(total_rows, n_videos × n_classes × coef)
```

where `n_videos` is the number of distinct videos in the test set and `n_classes` is the number of distinct answer values observed.

If no coefficient is defined for a dataset/task pair, the full test set is copied as-is (no subsampling).

### Coefficients

| Dataset | Task | coef | Full test size | Downsample size |
|---------|------|-----:|---------------:|----------------:|
| cholec80 | phase_recognition | 20 | 42,098 | 2,100 |
| multibypass140 | phase_recognition | 20 | 171,633 | 6,480 |
| grasp | phase_recognition | 30 | 42,897 | 1,650 |
| autolaparo | phase_recognition | 30 | 28,053 | 1,470 |
| heichole | action_recognition | 15 | 36,101 | 1,620 |
| cholect50 | tool_detection | 20 | 9,332 | 1,400 |
| cataracts | tool_detection | 5 | 18,533 | 5,375 |
| cataract-101 | phase_recognition | 10 | 12,503 | — |

Datasets not listed keep their full test sets (e.g. cholect50/triplet_detection, tool_localization; all skill assessment tasks; heico, pitvis, cholec80-CVS).

---

## Sampling Algorithm

Sampling is **stratified by video and label class**, with **evenly-spaced temporal selection** within each stratum.

### Step 1 — Bucket by (video, answer)

Each sample is assigned to a bucket `(video_id, answer_key)`. This guarantees that every video–class combination present in the data has at least one representative in the downsample.

### Step 2 — Mandatory coverage

One sample is selected from each non-empty bucket. Samples within a bucket are sorted by timestamp before selection.

### Step 3 — Extra allocation

If the target count exceeds the number of buckets, the remaining slots are distributed across buckets proportionally to their size using the **largest-remainder method** (Hamilton's method), which ensures integer allocations sum exactly to the target and minimises rounding error.

### Step 4 — Evenly-spaced temporal selection

Within each bucket, the required number of samples is selected at evenly-spaced positions along the temporal sequence:

```
positions = round(i × (n - 1) / (keep - 1))  for i = 0, 1, ..., keep-1
```

This spreads samples across the full duration of each video rather than clustering at the start or end.

---

## Output Format

Downsample files use exactly the same JSONL schema as the full test files. Each line is a JSON object with fields `id`, `answer`, `media`, and `metadata`. No additional fields are added.

The three evaluation file variants for each dataset/task follow a consistent naming convention:

| Suffix | Description |
|--------|-------------|
| `{task}.jsonl` | Full test set |
| `{task}_downsample.jsonl` | Stratified temporal subsample for standard evaluation |
| `{task}_hard.jsonl` | Hard subset selected for difficulty (see `docs/hard_subset_construction.md`) |

```json
{
  "id": "cholec80-phase_recognition-test-video51-000000",
  "answer": "preparation",
  "media": [{"kind": "image", "role": "primary", "path": "...", ...}],
  "metadata": {"dataset": "cholec80", "task": "phase_recognition", "video_id": "video51", ...}
}
```

---

## Dataset Coverage

The following dataset/task pairs are included in the evaluation benchmark. Entries marked *full* retain the complete test set.

| Dataset | Task | Downsample size | Source |
|---------|------|----------------:|--------|
| CholecT50 | tool_detection | 1,400 | subsampled |
| CholecT50 | tool_localization | 120 | full |
| CholecT50 | triplet_detection | 7,270 | full |
| Cholec80 | phase_recognition | 2,100 | subsampled |
| AutoLaparo | phase_recognition | 1,470 | subsampled |
| AutoLaparo | tool_detection | 438 | full |
| GRASP | phase_recognition | 1,650 | subsampled |
| GRASP | tool_detection | 1,125 | full |
| HeiChole | action_recognition | 1,620 | subsampled |
| HeiChole | skill_assessment | 12 | full |
| HeiChole | calot_skill_assessment | 12 | full |
| HeiChole | dissection_skill_assessment | 12 | full |
| HeiCo | phase_recognition | 4,057 | full |
| PitVis | phase_recognition | 1,155 | full |
| PitVis | tool_detection | 1,155 | full |
| MultiBypass140 | phase_recognition | 6,480 | subsampled |
| Cataracts | tool_detection | 5,375 | subsampled |
| Cholec80-CVS | cvs_assessment | 96 | full |
| **Total** | | **35,547** | |
