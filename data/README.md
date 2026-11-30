# `data/` — Unified Data Format Specification

This directory is documented. Dataset-specific notes (CholecT50, Cholec80-CVS, …) live in **§9** collapsible sections.

- Repo overview: root [`README.md`](../README.md)
- Benchmark API: [`docs/benchmarks.md`](../docs/benchmarks.md)

---

## Quick Reference — All Datasets and Tasks

| Dataset | Task | Level | Answer format | Metrics | Train | Test |
|---------|------|-------|---------------|---------|------:|-----:|
| CholecT50 | tool_detection | L1 | comma-sep labels | macro_f1, micro_f1, exact_match | 90,489 | 10,374 |
| CholecT50 | phase_recognition | L2 | single label | macro_f1, micro_f1, exact_match, Jaccard | 90,489 | 10,374 |
| CholecT50 | triplet_detection | L2 | list of `<I,V,T>` strings | macro_f1, micro_f1, exact_match | 79,997 | 7,270 |
| CholecT50 | tool_localization | L1 | list of `{instr, x1, y1, w, h}` | mIoU, recall@0.5, precision@0.5, f1@0.5 | 1,008 | 120 |
| Cholec80-CVS | cvs_assessment | — | `{c1, c2, c3}` ordinal 0–2 | per_key_acc, overall_mae, mean_weighted_kappa | 303 | 96 |
| Cholec80 | phase_recognition | L2 | single label | macro_f1, micro_f1, exact_match, Jaccard | 96,346 | 42,098 |
| HeiChole | phase_recognition | L2 | single label | macro_f1, micro_f1, exact_match, Jaccard | 63,829 | 9,635 |
| HeiChole | action_recognition | L2 | comma-sep labels | macro_f1, micro_f1, exact_match | 63,829 | 9,635 |
| HeiChole | skill_assessment / calot_skill / dissection_skill | L4 | ordinal score dict | per_key_acc, overall_mae, mean_weighted_kappa | 20 | 4 |
| AutoLaparo | phase_recognition | L2 | single label | macro_f1, micro_f1, exact_match, Jaccard | 55,172 | 28,053 |
| GRASP | phase_recognition | L2 | single label | macro_f1, micro_f1, exact_match, Jaccard | 73,619 | 42,897 |
| HeiCo | phase_recognition | L2 | single label | macro_f1, micro_f1, exact_match, Jaccard | 5,983 | 4,057 |
| Cataract-101 | phase_recognition | L2 | single label | macro_f1, micro_f1, exact_match, Jaccard | 36,850 | 12,503 |
| PitVis | phase_recognition | L2 | single label | macro_f1, micro_f1, exact_match, Jaccard | 3,390 | 1,155 |
| MultiBypass140 | phase_recognition | L2 | single label | macro_f1, micro_f1, exact_match, Jaccard | TBD | TBD |
| Cholec80 | tool_detection | L1 | comma-sep labels | macro_f1, micro_f1, exact_match | TBD | TBD |

Metric definitions: **§10**. Dataset format details and JSONL counts: **§9**.

---

## 0. What happens at load time (summary)

For each JSONL line, `load_tasks_from_jsonl` (`surgagent.datasets`) typically:

1. Fills **`goal`** from **`templates/{task}.txt`** and **`labels/`** (when a template exists).
2. If **`context.expand_interval_media`** is truthy and **`media`** has **1–2** items, **expands** to one entry per integer second in the interval (§3.2), then resolves paths. Otherwise **`media`** stays as stored on disk.
3. Sets **`frame_rate`** to `1.0` if missing; **resolves** relative **`media[].path`** (§8).
4. Builds a **`TaskInstance`** (`id`, `data`, `metadata`). On-disk rows **omit `goal`**; images are **paths only**, not embedded bytes.

---


## 1. Design Goals (General)

- **Unified loading**: One DataLoader for all datasets; specify `dataset`, `split`, `task` to load.
- **TaskInstance-ready**: JSONL rows map directly to `TaskInstance` after the loader fills `goal`, `frame_rate`, and resolves paths.
- **Extensible**: Add new datasets by creating `{dataset}/{split}/{task}.jsonl` plus `labels/` and `templates/`.
- **Split strategy**: Data follows original dataset splits. We use **train** and **val/test**; train may later be used for Knowledge Base (KB) construction.

---

## 2. Directory Structure (General)

```
{data_root}/
├── {dataset}/
│   ├── labels/
│   │   └── {task}.txt
│   ├── templates/
│   │   └── {task}.txt
│   ├── train/
│   │   └── {task}.jsonl
│   ├── val/
│   │   └── ...
│   └── test/
│       └── ...
```

**Rules:**
- Task data: `{data_root}/{dataset}/{split}/{task}.jsonl`
- Label space: `{data_root}/{dataset}/labels/{task}.txt` (one label per line)
- Goal template: `{data_root}/{dataset}/templates/{task}.txt` (placeholders such as `{labels}`, `{instruments}`, `{verbs}`, `{targets}` are filled at load time)

---

## 3. JSONL Schema (General)

Each line is a JSON object. The stored format is **minimal**: no `goal`, no `frame_rate`; `path` is relative. The loader fills these at load time.

### 3.1 `id` and key order

- **`id`** is required and must be unique per row.
- **Convention:** write **`id` as the first key** in each JSON object (CholecT50 exports from `cholect50_to_jsonl.py` follow this).
- **ID strings are dataset-specific.** Examples:
  - **CholecT50:** `cholect50-{task}-{split}-{video_id}-{frame_id}`
  - **Cholec80-CVS:** `cholec80-CVS-cvs_assessment-{split}-{videoNN}-t{t0}-{t1}`

Most frame-level tasks use **one record per frame**; multi-instance annotations (instruments, triplets, boxes) are **aggregated** into one row per frame with a list-valued or structured `answer`. Interval-based tasks (e.g. CVS) use **one record per annotated time window**; see §3.2.

### 3.2 Interval endpoint `media` and `expand_interval_media`

For tasks defined over a **wall-clock interval** with one image per calendar second, JSONL often stores only **1–2** `media` items (interval **start** and **end**, or one row if `start == end`). To materialize **every second** in `[interval_start_sec, interval_end_sec]` at load time:

| `context` field | Role |
|-----------------|------|
| **`expand_interval_media`** | Opt-in: `true`, `"1hz"`, `"second_grid"`, etc. If absent/false, **no** expansion. |
| **`interval_start_sec`**, **`interval_end_sec`** | Inclusive integer seconds from clip start. |
| **`video_fps`** | Stem multiplier (default **25**): stem = `second_index * video_fps` (e.g. `frame_000025.jpg` = second 1). |
| **`interval_media_basename`** | Optional; default `frame_{stem:06d}.jpg` (Python `.format(stem=…)`). |

**Rules:** Expansion runs only when `len(media)` is **1 or 2**. Rows with **3+** `media` entries are treated as fully enumerated and are **not** expanded (e.g. legacy multi-frame rows).

**Reuse:** Any future dataset can use the same `context` keys; no hard-coded dataset name in the loader. Public constant: `surgagent.datasets.EXPAND_INTERVAL_MEDIA_KEY` (`"expand_interval_media"`).

### 3.3 Field Descriptions

| Field | Required | Description |
|-------|----------|-------------|
| `id` | ✓ | Unique identifier (see format above) |
| `goal` | ✓ | Question text; filled by loader from template |
| `answer` | ✓ | Ground truth. May be a single value (string/number) or a list when multiple instances occur per frame (see task-specific sections) |
| `media` | ✓ | Media list; each item has `kind`, `path`, `role`, `mime_type`, `frame_index`, `timestamp_sec` |
| `context` | | Structured context (dataset, task, video_id, etc.); dataset-specific |
| `frame_rate` | | Frame rate, default 1.0; filled by loader |
| `metadata` | | Extra metadata; may include `difficulty`, `category` for condition-based analysis |

### 3.4 Media item format

- **`kind`:** `"image"` or `"video"`
- **`path`:** Relative or absolute (resolved per §8)
- **`role`:** Task-dependent. Frame tasks often use `primary`; after interval expansion, roles may include `primary`, `interval_start`, `interval_end`, `interval_mid`, `interval_support` (see §3.2).

---

## 4. Labels and Templates (General)

- **Labels** (`labels/{task}.txt`): One label per line. Fills `{labels}` in templates. For tasks with discrete label spaces (e.g., instruments, phases), lists the allowed values.
- **Templates** (`templates/{task}.txt`): Goal text with placeholders. `{labels}` → comma-separated labels. Some tasks (e.g., triplet_detection) use additional placeholders such as `{instruments}`, `{verbs}`, `{targets}` from a label-space file.

---

## 5. Split Strategy (General)

- **train**: Training set; may be used for Knowledge Base construction.
- **val** / **test**: Evaluation splits. Follow original dataset splits.

---

## 6. Preprocessing pipeline (general)

| Dataset | Script | Output under `data/` |
|--------|--------|----------------------|
| **CholecT50** | `scripts/preprocess/cholect50_to_jsonl.py` | `cholect50/{split}/{task}.jsonl` + `labels/` + `templates/` |
| **Cholec80-CVS** | `scripts/preprocess/preprocess_cholec80cvs.py` | `cholec80-CVS/train|test/cvs_assessment.jsonl` + `labels/` + `templates/`; **JPEGs** live under **`cholec80/frames/`** (shared with Cholec80, not under `cholec80-CVS/`) |

**CholecT50 pipeline (conceptual):**

```
Raw annotations → load_cholect50_tasks() → TaskInstance → per-frame aggregation / path prefix → JSONL + labels + templates
```

Scripts typically export **labels** and **goal templates**, **aggregate** multi-instance tasks (e.g. `triplet_detection`, `tool_localization`) into **one row per frame**, and write **relative paths** with a prefix. CholecT50 JSONL uses **`id` first** (§3.1).

Per-dataset details: **§9** below.

---

## 7. DataLoader API (general)

```python
from pathlib import Path
from surgagent.datasets import load_tasks_from_jsonl, EXPAND_INTERVAL_MEDIA_KEY

# CholecT50
tasks = load_tasks_from_jsonl(
    data_root=Path("data"),
    dataset="cholect50",
    task="tool_detection",
    split="val",
    max_tasks=10,  # optional
    resolve_paths=True,
    media_base=None,  # default: same as data_root
)

# Cholec80-CVS (after expansion, len(media) = interval length in seconds)
tasks = load_tasks_from_jsonl(
    data_root=Path("data"),
    dataset="cholec80-CVS",
    task="cvs_assessment",
    split="test",
)
```

**Parameters:** `data_root`, `dataset`, `task`, `split`, `max_tasks`, `resolve_paths`, `media_base`

**With `SurgKnowBench`:** `BenchmarkConfig(data_path=..., dataset=..., task_filter={"task": "..."})` then `benchmark.load_tasks(split=...)` uses the same JSONL path pattern (see root `README.md`).

**CholecT50:** With `--path-prefix cholect50/videos`, default `media_base=data_root` resolves to `data/cholect50/videos/VID68/...`. If paths are relative to the **repo root** instead of `data/`, set `media_base` accordingly.

**Cholec80-CVS:** Frame paths point at the **shared** Cholec80 tree: `cholec80/frames/videoXX/frame_XXXXXX.jpg`; with `media_base=data_root` → `data/cholec80/frames/...` (same layout as future `cholec80` dataset tasks, no duplicate JPEGs).

---

## 8. Path Resolution (General)

- Absolute `path`: use as-is.
- Relative `path`: resolve relative to `media_base` (default: `data_root`); fallback order: `media_base`, `data_root`, `data_root.parent`.

**Default video/frame location (CholecT50):**

JSONL stores relative paths. The dataloader resolves them with `media_base`.

**Recommended — Videos under data/cholect50/videos/:**
```
xxx/SurgAgentGym/data/cholect50/
├── labels/
├── templates/
├── val/
├── videos/                    # put extracted videos here
│   ├── VID68/
│   │   └── 000016.png
│   ├── VID70/
│   └── ...
```

`--path-prefix cholect50/videos` is the default. Paths become `cholect50/videos/VID68/000016.png`. With `data_root=Path("data")`, default `media_base=data_root` resolves to `data/cholect50/videos/VID68/000016.png`.

**Alternative — Raw folder structure:**
```
xxx/SurgAgentGym/
├── data/cholect50/
├── cholect50-challenge-val/   # labels/ + videos/
└── cholect50-challenge-train/
```
Preprocess without `--path-prefix`; paths default to `cholect50-challenge-val/videos/VID68/000016.png`; set `media_base=data_root.parent` when loading.

**Cholec80-CVS (recommended layout):**

JPEGs are **not** under `cholec80-CVS/`; they live next to the shared Cholec80 tree:

```
data/cholec80/
└── frames/video01/ … video80/   # frame_XXXXXX.jpg, stem = video_fps * second_index

data/cholec80-CVS/
├── labels/
├── templates/
├── train/cvs_assessment.jsonl
└── test/cvs_assessment.jsonl
```

---

## 9. Datasets (expandable)

### Current Exported JSONL Counts (2026-04-02)

These counts reflect the JSONL files currently present under `data/` after rerunning
the checked-in preprocessing scripts on **2026-04-02**. Debug files are kept only
under `test/`.

**CholecT50**

| Split | Task | Rows | Debug rows |
|------|------|------:|-----------:|
| train | tool_detection | 88636 | - |
| train | phase_recognition | 88636 | - |
| train | triplet_detection | 79941 | - |
| train | tool_localization | 1008 | - |
| test | tool_detection | 9332 | 5 |
| test | phase_recognition | 9332 | 5 |
| test | triplet_detection | 7270 | 5 |
| test | tool_localization | 120 | 5 |

**HeiChole**

| Split | Task | Rows | Debug rows |
|------|------|------:|-----------:|
| train | action_recognition | 63829 | - |
| train | phase_recognition | 63829 | - |
| train | tool_detection | 63829 | - |
| train | skill_assessment | 20 | - |
| train | calot_skill_assessment | 20 | - |
| train | dissection_skill_assessment | 20 | - |
| test | action_recognition | 9635 | 5 |
| test | phase_recognition | 9635 | 5 |
| test | tool_detection | 9635 | 5 |
| test | skill_assessment | 4 | 4 |
| test | calot_skill_assessment | 4 | 4 |
| test | dissection_skill_assessment | 4 | 4 |

**Cholec80-CVS**

| Split | Task | Rows | Debug rows |
|------|------|------:|-----------:|
| train | cvs_assessment | 303 | - |
| test | cvs_assessment | 96 | 5 |

**Cataract-101**

| Split | Task | Rows | Debug rows |
|------|------|------:|-----------:|
| train | phase_recognition | 36850 | - |
| test | phase_recognition | 12503 | 10 |

**Additional Phase / Step Recognition Exports (checked 2026-04-10)**

| Dataset | Train rows | Test rows | Test debug rows | Notes |
|------|------:|------:|-----------:|------|
| Cholec80 | 96346 | 42098 | 7 | `phase_recognition` |
| AutoLaparo | 55172 | 28053 | 7 | `phase_recognition` |
| GRASP | 73619 | 42897 | 11 | `phase_recognition` |
| HeiCo | 5983 | 4057 | 14 | `phase_recognition` |
| PitVis | 3390 | 1155 | 12 | task key is `phase_recognition` but labels are surgical steps; frame directories are currently present for all 25 videos |
| MultiBypass140 | 424,332 | 171,633 | 12 | partial fold-0 `phase_recognition` export currently present; covers 74/100 train and 27/40 test videos with extracted frames, so the export is still incomplete |

<details>
<summary><b>CholecT50</b> — laparoscopic cholecystectomy, 4 tasks</summary>

### Tasks

| Task | Level | Description | Answer format |
|------|-------|-------------|---------------|
| tool_detection | L1 | Which instruments are visible in the frame | Comma-separated string; multiple instruments allowed |
| phase_recognition | L2 | Current surgical phase | Single label |
| triplet_detection | L2 | Action triplets (instrument, verb, target) | List of strings; multiple triplets per frame |
| tool_localization | L1 | Bounding boxes for all instruments | List of `{instrument, x1, y1, w, h}`; multiple boxes per frame |

All four tasks use **one record per frame**. For tool_detection, triplet_detection, and tool_localization, a single frame may contain multiple instances (e.g., multiple instruments, multiple actions, multiple bounding boxes); the `answer` field aggregates them accordingly.

### JSONL Examples

**tool_detection** (one or more instruments per frame):
```json
{
  "id": "cholect50-tool_detection-val-VID68-000303",
  "answer": "grasper, irrigator",
  "media": [{"kind": "image", "role": "primary", "path": "cholect50/videos/VID68/000303.png", "mime_type": "image/jpeg", "frame_index": 303, "timestamp_sec": 303.0}],
  "context": {"dataset": "cholect50", "task": "tool_detection", "surgery_type": "laparoscopic cholecystectomy", "split": "val", "video_id": "VID68", "phase_hint": "carlot-triangle-dissection"},
  "metadata": {"dataset": "cholect50", "task": "tool_detection", "task_level": "L1", "split": "val", "video_id": "VID68", "frame_id": 303}
}
```

**phase_recognition** (single label per frame):
```json
{
  "id": "cholect50-phase_recognition-val-VID68-000016",
  "answer": "preparation",
  "media": [...],
  "context": {"dataset": "cholect50", "task": "phase_recognition", "split": "val", "video_id": "VID68"},
  "metadata": {...}
}
```

**triplet_detection** (multiple triplets per frame):
```json
{
  "id": "cholect50-triplet_detection-val-VID68-000016",
  "answer": ["<grasper, grasp, gallbladder>", "<grasper, retract, liver>"],
  "media": [{"kind": "image", "role": "primary", "path": "cholect50/videos/VID68/000016.png", ...}],
  "context": {"dataset": "cholect50", "task": "triplet_detection", "surgery_type": "laparoscopic cholecystectomy", "split": "val", "video_id": "VID68", "phase_hint": "preparation"},
  "metadata": {"dataset": "cholect50", "task": "triplet_detection", "task_level": "L2", "split": "val", "video_id": "VID68", "frame_id": 16}
}
```

**tool_localization** (multiple bounding boxes per frame):
```json
{
  "id": "cholect50-tool_localization-val-VID68-000016",
  "answer": [
    {"instrument": "grasper", "x1": 0.508, "y1": 0.217, "w": 0.305, "h": 0.279},
    {"instrument": "grasper", "x1": 0.342, "y1": 0.652, "w": 0.248, "h": 0.166},
    {"instrument": "grasper", "x1": 0.456, "y1": 0.712, "w": 0.420, "h": 0.279}
  ],
  "media": [{"kind": "image", "role": "primary", "path": "cholect50/videos/VID68/000016.png", ...}],
  "context": {"dataset": "cholect50", "task": "tool_localization", "surgery_type": "laparoscopic cholecystectomy", "split": "val", "video_id": "VID68", "phase_hint": "preparation"},
  "metadata": {"dataset": "cholect50", "task": "tool_localization", "task_level": "L1", "split": "val", "video_id": "VID68", "frame_id": 16}
}
```

### Labels

| File | Content |
|------|---------|
| **tool_detection.txt** | Instrument labels: grasper, bipolar, hook, scissors, clipper, irrigator |
| **phase_recognition.txt** | Phase labels: preparation, carlot-triangle-dissection, clipping-and-cutting, gallbladder-dissection, gallbladder-packaging, cleaning-and-coagulation, gallbladder-extraction |
| **triplet_detection.txt** | 100 triplet labels (for evaluation) |
| **triplet_detection_label_space.txt** | Merged label space with `[instruments]`, `[verbs]`, `[targets]` sections; used by the goal template |
| **tool_localization.txt** | Instrument labels (same as tool_detection); used to constrain valid instrument names in bounding-box output |

### Templates

| Task | Template summary |
|------|------------------|
| tool_detection | Which surgical instruments are visible? One or multiple may occur; if none, output empty. Return a comma-separated list from: {labels}. |
| phase_recognition | What is the current surgical phase? Return exactly one label from: {labels}. |
| triplet_detection | Identify all surgical action triplets. Each triplet is `<instrument, verb, target>`. One or multiple may occur; if none, output empty. Label space: {instruments}, {verbs}, {targets}. Output: one triplet per line. |
| tool_localization | Locate all surgical instruments. One or multiple may occur; if none, output empty. Return bounding boxes as one per line: `<instrument, x1, y1, w, h>`. Instruments: {labels}. Each dimension in range [0, 1]. |

### Preprocessing

**Script:** `scripts/preprocess/cholect50_to_jsonl.py`

```bash
# Val only (videos go to data/cholect50/videos/ by default)
python scripts/preprocess/cholect50_to_jsonl.py \
  --source ../cholect50-challenge-val \
  --output-root ./data --splits val

# With train set (when available)
python scripts/preprocess/cholect50_to_jsonl.py \
  --source ../cholect50-challenge-val \
  --source-train ../cholect50-challenge-train \
  --output-root ./data --splits train val
```

**Options:**

| Option | Description |
|--------|-------------|
| `--source` | Raw data root (val, or all splits if no --source-train/test) |
| `--source-train` | Train data root (labels/VID01..35, videos/VID01..35) |
| `--source-test` | Test data root (labels/VID46..50, videos/VID46..50) |
| `--path-prefix` | Media path prefix. Default: `cholect50/videos`. Use `''` to keep source folder name. |
| `--path-prefix-train` | Path prefix for train (if different) |
| `--path-prefix-test` | Path prefix for test (if different) |
| `--output-root` | Output root; creates `cholect50/{split}/{task}.jsonl` |
| `--tasks` | Tasks to export (default: all 4) |
| `--splits` | Splits to export (default: train val test) |
| `--media-mode` | image / video / both |
| `--max-tasks` | Cap per task+split (debugging) |

**Train data structure:** Same as val — `labels/VID01.json`..`VID35.json`, `videos/VID01/`..`VID35/` with frame images.

**Split:** train=VID01–35, val=VID36–45, test=VID46–50 (paper split)

</details>

---

<details>
<summary><b>Cholec80-CVS</b> — Critical View of Safety (CVS) on Cholec80</summary>

**Task:** `cvs_assessment` — one row per **annotated time interval**. Ground truth: **`{"c1","c2","c3"}`** with integer values **`0`, `1`, `2`** (Sanford–Strasberg rubric per criterion; same scale as the Cholec80-CVS xlsx). Prompt / output contract: **`templates/cvs_assessment.txt`**.

**On disk vs after load:** JSONL **`media`** lists **interval endpoints only** (1–2 images; `context` has `interval_start_sec`, `interval_end_sec`, `video_fps`, **`expand_interval_media`: true**). After load (§3.2), **`media`** lists **one path per integer second** in the interval (1 Hz); still **paths only**, not pixels.

**Task id:** `cholec80-CVS-cvs_assessment-{split}-{videoNN}-t{t0}-{t1}`. **Provenance:** `metadata.excel_row` (1-based xlsx row).

**Frames:** `cholec80/frames/videoXX/frame_{fps*s:06d}.jpg` (default **25** fps: second 0 → `frame_000000.jpg`, second 1 → `frame_000025.jpg`). Shared with **`data/cholec80/frames/`** for non-CVS Cholec80 tasks.

**Preprocess:** `scripts/preprocess/preprocess_cholec80cvs.py --xlsx … --output-root data --frames-root data/cholec80/frames [--video-fps 25]`. JSONL can be generated **without** `frames/`. **`--require-frames`**: drop a row if **any** second in the interval has a missing JPEG.

**Splits:** train = videos **1–48**, test = **49–80**.

**Benchmark:**

```python
from pathlib import Path
from benchmarks.surgknow_bench import SurgKnowBench
from surgagent.benchmark.base import BenchmarkConfig

benchmark = SurgKnowBench(BenchmarkConfig(
    data_path=Path("data"),
    dataset="cholec80-CVS",
    task_filter={"task": "cvs_assessment"},
))
tasks = benchmark.load_tasks(split="test")  # or "train"
```

```bash
python scripts/run_batch.py --benchmark SurgKnowBench --agent openai --model gpt-4o-mini \
  --data-path data --dataset cholec80-CVS --task cvs_assessment --split test \
  --max-tasks 1 --output results/cvs_eval.jsonl
```

**Before running (multimodal):** place extracted frames under **`data/cholec80/frames/videoXX/`** so each `media[].path` in JSONL resolves (e.g. `data/cholec80/frames/video49/frame_….jpg` for test split). Same tree as future **`cholec80`** tasks.

**xlsx columns:** `video`, `critical_view`, `initial_minute`, `initial_second`, `final_minute`, `final_second`, `two_structures`, `cystic_plate`, `hepatocystic_triangle`, `Total`.

</details>

---

<details>
<summary><b>Cholec80</b> — laparoscopic cholecystectomy, tool_detection</summary>

### Tasks

| Task | Description |
|------|-------------|
| tool_detection | Which instruments are visible |

### Notes

- Preprocessing script: TBD
- **Frames:** use **`data/cholec80/frames/videoXX/frame_{stem:06d}.jpg`** (same layout as **Cholec80-CVS** JSONL paths; one shared directory for all Cholec80-based tasks)

</details>

---

<details>
<summary><b>Endoscapes</b> — segmentation</summary>

### Tasks

| Task | Description |
|------|-------------|
| segmentation | Semantic / instance segmentation |

### Notes

- Preprocessing script: TBD
- Different annotation format (COCO-style)

</details>

---

## 10. Evaluation Metrics

### Metric definitions

**Micro F1** — pools TP/FP/FN across all frames and classes globally; dominated by high-frequency classes (e.g. grasper). Returned as `f1` / `precision` / `recall`.

**Macro F1** — computes per-class F1 then averages uniformly; treats each class equally regardless of frequency. Community standard for surgical tool detection. Returned as `macro_f1`; full breakdown in `per_class_f1` (stripped from CSV output).

**Jaccard** — `|pred ∩ gt| / |pred ∪ gt|` over label sets per frame, then micro-pooled. Stricter than F1.

**mIoU** — mean IoU of predicted boxes matched to GT via Hungarian assignment (label mismatch forces IoU=0). Unmatched GT boxes score 0.

**Recall / Precision / F1 @ IoU threshold** — a predicted box is a TP if its best-matched GT box has IoU ≥ threshold (default 0.5). `f1@0.5` derived as `2PR/(P+R)`.

**Overall MAE** — mean absolute error averaged across all ordinal keys and samples. Returned as `overall_mae`; per-key breakdown in `per_key_mae`.

**Mean weighted kappa** — quadratic-weighted Cohen's κ per ordinal key, then averaged. Predicting `0` when GT=`2` costs 4× vs predicting `1` when GT=`2`. Standard for CVS and surgical skill assessment. Returned as `mean_weighted_kappa`; per-key breakdown in `per_key_weighted_kappa`.

**Spearman** — rank correlation per ordinal key across all samples (skill tasks only). Returned in `per_key_spearman`.

---

## 11. Verification

```bash
# CholecT50 (put videos under data/cholect50/videos/ when using default prefix)
python scripts/preprocess/cholect50_to_jsonl.py \
  --source ../cholect50-challenge-val \
  --output-root ./data --splits val \
  --path-prefix cholect50/videos

# Cholec80-CVS (adjust --xlsx path)
python scripts/preprocess/preprocess_cholec80cvs.py \
  --xlsx cholec80-CVS.xlsx \
  --output-root data \
  --frames-root data/cholec80/frames
```

```bash
# Quick load check (repo root; default media_base=data_root)
python -c "
from pathlib import Path
from surgagent.datasets import load_tasks_from_jsonl

data_root = Path('data')

tasks = load_tasks_from_jsonl(
    data_root, 'cholect50', 'tool_detection', 'val', max_tasks=2)
for t in tasks:
    print('cholect50', t.id, '| media:', len(t.media))

tasks = load_tasks_from_jsonl(
    data_root, 'cholec80-CVS', 'cvs_assessment', 'train', max_tasks=1)
for t in tasks:
    t0 = int(t.context['interval_start_sec'])
    t1 = int(t.context['interval_end_sec'])
    if t1 < t0:
        t0, t1 = t1, t0
    print('cvs', t.id, '| media:', len(t.media), '| expected:', t1 - t0 + 1)
"
```
