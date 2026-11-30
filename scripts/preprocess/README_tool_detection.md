# Tool Detection Preprocessing — Implementation Summary

Scripts for building `tool_detection.jsonl` for PitVis, CATARACTS, AutoLAPARO, and GraSP.
See `PLAN_tool_detection.md` for the original design plan.
Use `--debug` when you also want `test/tool_detection_debug.jsonl`.

---

## Primary Dataset Summary

The primary tool-detection dataset set in this repo is:

| Dataset | Surgery type | Status |
|---|---|---|
| `cholect50` | laparoscopic cholecystectomy | existing reference implementation |
| `pitvis` | endoscopic pituitary surgery | implemented |
| `cataracts` | cataract surgery | implemented |
| `autolaparo` | laparoscopic hysterectomy | implemented |
| `grasp` | robot-assisted radical prostatectomy | implemented |

`HeiChole` is intentionally excluded from this summary, even though its export exists,
because `CholecT50` already covers the laparoscopic cholecystectomy setting.

---

## Scripts

| Script | Dataset | Purpose |
|---|---|---|
| `preprocess_pitvis_tool_detection.py` | PitVis | Tool detection JSONL from CSV annotations |
| `extract_cataracts_frames.py` | CATARACTS | Extract 1fps JPEGs from `videos.zip`, caching mp4 files under `videos/micro/` |
| `preprocess_cataracts.py` | CATARACTS | Tool detection JSONL from `ground_truth.zip` (`2017` or `2020`) |
| `extract_autolaparo_task3.py` | AutoLAPARO | Unzip Task3 `imgs.zip` + `masks.zip` |
| `preprocess_autolaparo_tool_detection.py` | AutoLAPARO | Tool detection from segmentation masks |
| `preprocess_grasp_tool_detection.py` | GraSP | Tool detection from short-term COCO annotations |

---

## Usage

### Step 1 — Frame extraction

```bash
# CATARACTS: extract 1fps JPEGs from videos.zip (~126 GB)
# Matching mp4 files are also cached under data/cataracts/videos/micro/
python scripts/preprocess/extract_cataracts_frames.py \
    --cataracts-dir data/cataracts --output-root data

# AutoLAPARO Task3: unzip imgs + masks
python scripts/preprocess/extract_autolaparo_task3.py --data-root data

# PitVis: extract frames (if not already done)
python scripts/preprocess/extract_pitvis_frames.py \
    --data-root data \
    --output-root data

# Equivalent explicit form:
python scripts/preprocess/extract_pitvis_frames.py \
    --videos-dir data/pitvis \
    --output-root data
```

### Step 2 — Build JSONL

```bash
python scripts/preprocess/preprocess_pitvis_tool_detection.py \
    --data-root data --output-root data --debug

python scripts/preprocess/preprocess_cataracts.py \
    --data-root data --output-root data --debug

# Force a specific CATARACTS release if needed:
python scripts/preprocess/preprocess_cataracts.py \
    --data-root data --output-root data --release 2020 --debug

python scripts/preprocess/preprocess_autolaparo_tool_detection.py \
    --data-root data --output-root data --debug

python scripts/preprocess/preprocess_grasp_tool_detection.py \
    --data-root data --output-root data --debug
```

The commands above write:
- `{dataset}/train/tool_detection.jsonl`
- `{dataset}/test/tool_detection.jsonl`
- `{dataset}/test/tool_detection_debug.jsonl`

### Verification

```bash
for ds in pitvis cataracts autolaparo grasp; do
  python - <<EOF
import json
path = "data/$ds/test/tool_detection.jsonl"
records = [json.loads(l) for l in open(path)]
print(f"$ds test: {len(records)} records")
r = records[0]
assert set(r) == {"id", "answer", "media", "metadata"}, f"bad keys: {set(r)}"
assert isinstance(r["answer"], list)
print(f"  schema OK | sample: {r['id']} | tools: {r['answer'][:3]}")
EOF
done
```

---

## Design Notes

### PitVis — instrument names now come from the official map file
`preprocess_pitvis_tool_detection.py` reads `data/pitvis/map_instruments.csv` when available.
The built-in label table is now only a fallback for incomplete local copies.

### CATARACTS — release-aware split handling
`preprocess_cataracts.py` supports both release layouts found in the public bundle:
- `CATARACTS_2017`: `train_gt -> train`, `test_gt -> test`
- `CATARACTS_2020`: `train_gt + dev_gt -> train`, `test_gt -> test`

`--release auto` prefers `2017` when both are bundled, so the older benchmark stays the default.

### GraSP — switched from masks to short-term COCO JSON
Original plan used PNG segmentation masks from `GraSP_1fps/segmentations/`. Switched to
`grasp_short-term_{train,test}.json` (COCO-style with `category_id` per annotation instance) —
simpler, more authoritative, covers all annotated frames without per-case mask lookups.
The label list is now read from the annotation JSON `categories` instead of a hardcoded table.

### HeiChole — already set up
`HeiChole` already has a working named tool-detection pipeline in
`scripts/preprocess/preprocess_heichole.py`, and the generated outputs live at
`data/heichole/{train,test}/tool_detection.jsonl` with 7 instrument classes.
We keep the export available, but do not count `HeiChole` in the primary
tool-detection dataset summary because `CholecT50` already covers the same
laparoscopic cholecystectomy procedure family.
