# Hard Subset Construction

This document describes how the SurgAgentGym hard subset is built from the downsample evaluation pool. The current hard subset contains 952 samples selected to be challenging for a panel of open-source vision-language models, using the average no-tool error across the panel as the primary hardness signal.

---

## Overview

The construction pipeline has two stages:

1. **Stage-1 panel scoring** — score all downsample samples using existing no-tool inference results from the open-source model panel; keep all small tasks and the hardest candidates from large tasks.
2. **Final selection and export** — retain all small-task samples and select the top 50 samples per large task by `PanelError`, yielding a compact 900-1000 sample hard subset.

**Scripts:**

| Stage | Script |
|-------|--------|
| Stage-1 panel scoring | `scripts/build_stage1_hard_subset.py` |
| Final selection and export | `scripts/build_final_hard_subset.py` |

---

## Stage 1 — Panel Scoring

### Input

All samples from the downsample pool for which:
- The ground truth can be parsed.
- At least 4 open-source panel model predictions can be parsed.

By default, the scoring panel is auto-discovered from open-source vLLM no-tool runs under `results/v0/no_tool`. Closed-source result files such as `gpt_*` and `claude_*` are not part of the panel.

The current available vLLM panel includes:

- `qwen3_vl_32b_instruct`
- `qwen3_vl_8b_instruct`
- `qwen3_vl_8b_instruct_thinking`
- `qwen2_5_vl_7b_instruct`
- `qwen2_5_vl_32b_instruct`
- `qwen2_5_vl_72b_instruct`
- `internvl2_5_8b`
- `internvl2_5_26b`
- `internvl2_5_78b`
- `internvl3_14b`
- `gemma_3_27b_it`
- `medgemma_27b_it`
- `pixtral_12b_2409`
- `lingshu_32b`
- `huatuogpt_vision_34b_hf`

The panel can be overridden with `--panel-model-tags` or narrowed with `--exclude-model-tags`.

### Panel hard score

Each parseable model prediction receives a task-normalized performance score:

```
ModelError(model, sample) = 1 - Perf(model, sample)
```

The sample hardness score is the mean error across parseable panel predictions:

```
PanelError(sample) = mean_m ModelError(m, sample)
```

`Perf` is computed per task type using single-pass inference results:

| Task type | `Perf` definition |
|-----------|-------------------|
| `phase_recognition` | 1 if correct label, else 0 |
| `tool_detection`, `action_recognition` | sample-level Jaccard similarity |
| `triplet_detection` | sample-level triplet-set Jaccard similarity |
| `tool_localization` | greedy-matched box IoU similarity |
| `cvs_assessment` | 1 - normalized MAE (scale 0-2) |
| `skill_assessment` variants | 1 - normalized MAE (scale 1-5) |

The script also records diagnostic fields that are not used as weighted scoring terms:

- `PanelFailRate`: fraction of panel models below the task-specific success threshold.
- `Disagreement`: mean pairwise prediction distance across parseable panel predictions.
- `NValidModels`: number of parseable panel predictions.

These fields help audit the hard subset, but final ranking is by `PanelError` first.

### Selection per task

- **Small tasks** (≤ 300 clean samples, or explicitly designated): all clean samples are kept.
  - Designated small tasks: cholec80-CVS/cvs_assessment, heichole/skill\_assessment, heichole/calot\_skill\_assessment, heichole/dissection\_skill\_assessment, cholect50/tool\_localization.
- **Large tasks**: keep the top 12% by `PanelError`, with a minimum of 50 and a maximum of 200 per task.

### Stage-1 output

Candidate samples are written to:
```
results/hard_subset/stage1_candidate_pool.jsonl
results/hard_subset/stage1_candidate_scores.csv
```

---

## Stage 2 — Final Selection and Export

### Stratified sampling

To maintain coverage across all tasks:
- Small tasks: all samples are kept.
- Large tasks: samples are ranked by `PanelError` descending; the current exported hard subset keeps the top 50 samples per large task.

The exported top-50 hard subset was generated with:

```
python3 scripts/build_final_hard_subset.py \
  --target-min 900 \
  --target-max 952 \
  --min-per-task 20 \
  --scores-csv results/hard_subset/final_panel_top50_scores.csv \
  --summary-json results/hard_subset/final_panel_top50_summary.json
```

With 252 small-task samples retained in full and 14 large tasks capped at 50 samples each, this yields 952 samples total.

### Final output statistics

| Metric | Value |
|--------|-------|
| Final selected | 952 |
| Small-task samples retained | 252 |
| Large-task samples retained | 700 |

### Per-task breakdown

| Dataset | Task | Selected |
|---------|------|---------:|
| autolaparo | phase_recognition | 50 |
| autolaparo | tool_detection | 50 |
| cataract-101 | phase_recognition | 50 |
| cataracts | tool_detection | 50 |
| cholec80 | phase_recognition | 50 |
| cholec80-CVS | cvs_assessment | 96 |
| cholect50 | tool_detection | 50 |
| cholect50 | tool_localization | 120 |
| cholect50 | triplet_detection | 50 |
| grasp | phase_recognition | 50 |
| grasp | tool_detection | 50 |
| heichole | action_recognition | 50 |
| heichole | calot_skill_assessment | 12 |
| heichole | dissection_skill_assessment | 12 |
| heichole | skill_assessment | 12 |
| heico | phase_recognition | 50 |
| multibypass140 | phase_recognition | 50 |
| pitvis | phase_recognition | 50 |
| pitvis | tool_detection | 50 |
| **Total** | | **952** |

### Output format

The final hard subset is exported in the **identical format** as the original downsample files — no scoring fields are added. Each file contains only the fields `id`, `answer`, `media`, and `metadata`.

Files are written alongside the corresponding downsample files, one file per dataset/task pair, named `{task}_hard.jsonl`:

```
data/
  autolaparo/test/
    phase_recognition_downsample.jsonl
    phase_recognition_hard.jsonl
    tool_detection_downsample.jsonl
    tool_detection_hard.jsonl
  cataract-101/test/
    phase_recognition_downsample.jsonl
    phase_recognition_hard.jsonl
  cataracts/test/
    tool_detection_downsample.jsonl
    tool_detection_hard.jsonl
  cholec80/test/
    phase_recognition_downsample.jsonl
    phase_recognition_hard.jsonl
  cholec80-CVS/test/
    cvs_assessment_downsample.jsonl
    cvs_assessment_hard.jsonl
  cholect50/test/
    tool_detection_downsample.jsonl    tool_detection_hard.jsonl
    tool_localization_downsample.jsonl
    tool_localization_hard.jsonl
    triplet_detection_downsample.jsonl
    triplet_detection_hard.jsonl
  grasp/test/
    phase_recognition_hard.jsonl
    tool_detection_hard.jsonl
  heichole/test/
    action_recognition_hard.jsonl
    skill_assessment_hard.jsonl
    calot_skill_assessment_hard.jsonl
    dissection_skill_assessment_hard.jsonl
  heico/test/
    phase_recognition_hard.jsonl
  multibypass140/test/
    phase_recognition_hard.jsonl
  pitvis/test/
    phase_recognition_hard.jsonl
    tool_detection_hard.jsonl
```

Full per-sample scores for the current top-50 export (including `panel_error`, `panel_fail_rate`, and `disagreement`) are retained in:
```
results/hard_subset/final_panel_top50_scores.csv
results/hard_subset/final_panel_top50_summary.json
```
