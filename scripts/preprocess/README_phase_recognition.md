# Phase Recognition Dataset Setup

Preprocessing pipeline for 6 phase recognition datasets. All scripts live in
`scripts/preprocess/`. All JSONL output lands under `data/{dataset}/`.

Reference pattern: `cataract-101` (already complete).

---

## Dataset Overview

| Dataset | Surgery type | # Phases | Split | Frames | Status |
|---------|-------------|----------|-------|--------|--------|
| cholec80 | Laparoscopic cholecystectomy | 7 | CAMMA overlap-adjusted, aligned with Cholec80-CVS: 43 train / 15 test | ✅ pre-extracted JPG 25-step | ✅ JSONL done |
| autolaparo | Laparoscopic hysterectomy | 7 | Official 10/4/7 → val→train: 14 train / 7 test | ✅ pre-extracted PNG 1fps | ✅ JSONL done |
| grasp | Robot-assisted prostatectomy | 11 | Official 8/5 cases | ✅ pre-extracted JPG 1fps | ✅ JSONL done |
| heico | Laparoscopic colorectal (3 procedures) | 14 | Official train(Procto+Rectal) / test(all 3 + zero-shot Sigmoid) | ✅ pre-extracted PNG 1.5s | ✅ JSONL done |
| multibypass140 | Laparoscopic gastric bypass | 12 | Official 5-fold CV; export fold 0 with val→train | ⚠️ 16/140 extracted | ⏳ pending extraction |
| pitvis | Endoscopic pituitary surgery | 14 steps | Official public split suggestion: 20 train / 5 val → export val as test | ✅ frame dirs present for 25/25 videos | ✅ JSONL done |

---

## Data Sources

Datasets are symlinked from `/nfs/data8/jingpei/vitagent/SurgICL/data/`:

```bash
data/autolaparo    -> /nfs/data8/jingpei/vitagent/SurgICL/data/autolaparo
data/multibypass140 -> /nfs/data8/jingpei/vitagent/SurgICL/data/multibypass140
data/grasp         -> /nfs/data8/jingpei/vitagent/SurgICL/data/grasp
data/pitvis        -> /nfs/data8/jingpei/vitagent/SurgICL/data/pitvis
data/heico         -> /nfs/data8/jingpei/vitagent/SurgICL/data/heico
# cholec80 is already in data/cholec80 (no symlink needed)
```

---

## Execution Steps

Run all commands from the project root: `/nfs/data8/jingpei/vitagent/SurgAgentGym`

### Step 1 — Symlinks
**Status: ✅ done (2025-04-09)**

```bash
cd data
# Safe to rerun: replace existing symlinks instead of nesting links inside targets.
ln -sfnT /nfs/data8/jingpei/vitagent/SurgICL/data/autolaparo autolaparo
ln -sfnT /nfs/data8/jingpei/vitagent/SurgICL/data/multibypass140 multibypass140
ln -sfnT /nfs/data8/jingpei/vitagent/SurgICL/data/grasp grasp
ln -sfnT /nfs/data8/jingpei/vitagent/SurgICL/data/pitvis pitvis
ln -sfnT /nfs/data8/jingpei/vitagent/SurgICL/data/heico heico
cd ..
```

---

### Step 2 — Preprocess ready datasets
**Status: ✅ done (2025-04-09)**

Frames fully available; re-run anytime to regenerate JSONL.

```bash
python scripts/preprocess/preprocess_cholec80.py \
    --data-root data --output-root data --debug

python scripts/preprocess/preprocess_autolaparo.py \
    --data-root data --output-root data --debug

python scripts/preprocess/preprocess_grasp.py \
    --data-root data --output-root data --debug

python scripts/preprocess/preprocess_heico.py \
    --data-root data --output-root data --debug
```

Output row counts after last run:

| Dataset | Train | Test |
|---------|-------|------|
| cholec80 | 96,346 | 42,098 |
| autolaparo | 55,172 | 28,053 |
| grasp | 73,619 | 42,897 |
| heico | 5,983 | 4,057 |

---

### Step 3 — Extract MultiBypass140 frames (one-time, slow)
**Status: ⏳ 16/140 videos extracted (BBP40–BBP55)**

Script skips already-extracted frames automatically.

```bash
python scripts/preprocess/extract_multibypass140_frames.py \
    --videos-root data/multibypass140 \
    --output-root data
```

Annotation source: `data/multibypass140/multibypass06_corrected/labels/{bern,strasbourg}/labels/{train,val,test}/*.pickle`
Output: `data/multibypass140/frames/{BBP01..BBP70,SBP01..SBP70}/frame_{f:06d}.jpg`

### Step 4 — Preprocess MultiBypass140
**Status: ⏳ pending (run after Step 3)**

```bash
python scripts/preprocess/preprocess_multibypass140.py \
    --data-root data --output-root data \
    --fold 0 \
    --require-frames --debug
```

---

### Step 5 — Extract PitVis frames (one-time)
**Status: ⏳ 3/25 videos extracted (video_01–video_03)**

```bash
python scripts/preprocess/extract_pitvis_frames.py \
    --videos-dir data/pitvis \
    --output-root data
```

Output: `data/pitvis/frames/video_{id:02d}/frame_{f:06d}.jpg`
FPS: 24 (confirmed from `video_encoder_details.txt` + ffprobe)

### Step 6 — Preprocess PitVis
**Status: ⏳ pending (run after Step 5)**

```bash
python scripts/preprocess/preprocess_pitvis.py \
    --data-root data --output-root data \
    --require-frames --debug
```

---

### Step 7 — Sanity check
```bash
for ds in cholec80 autolaparo grasp heico multibypass140 pitvis; do
    for split in train test; do
        f="data/$ds/$split/phase_recognition.jsonl"
        [ -f "$f" ] && echo "$f: $(wc -l < $f) rows" || echo "$f: MISSING"
    done
done
```

---

## Notes & Known Issues

### Split ratios
Official splits are used for all datasets. Ratios are not 4:1 by design:
- **cholec80**: CAMMA overlap-adjusted split, aligned with Cholec80-CVS: 43 train / 15 test
- **autolaparo**: 14 train / 7 test after val→train merge (~2:1)
- **grasp**: 8/5 cases (~1.7:1)
- **heico**: train = Proctocolectomy+Rectal Resection only; test includes Sigmoid Resection as zero-shot set (intentional in paper)
- **pitvis**: official public split suggestion uses validation videos 01, 12, 21, 24, 25; we export that validation set as test
- **multibypass140**: official 5-fold CV; we export fold 0 with validation merged into train

### HeiCo phase names
Phase IDs 0–13 sourced from Maier-Hein et al. 2021 (Nature Scientific Data, arXiv:2005.03501).
Phase 13 ("exception") is the catch-all class for non-standard frames.
Not all 14 phases appear in all 3 procedure types.

### MultiBypass140 phase names
Phase IDs 0–11 sourced from `tables/phase.csv` in
[CAMMA-public/MultiBypass140](https://github.com/CAMMA-public/MultiBypass140).
IDs 12 (`out_of_body`) and 13 (`severe_index`) are meta-categories not present
in the corrected label pickles; excluded from label space.

### PitVis task naming
PitVis uses "surgical steps" (14 steps), not traditional phases. We use
`task = "phase_recognition"` for consistency. The prompt template says
"surgical step" instead of "surgical phase".

### AutoLaparo frame format
Frames are PNG (`mime_type: image/png`), unlike other datasets which use JPEG.

### HeiCo sampling rate
Frames are at 1.5-second intervals (not exactly 1 Hz).
`timestamp_sec` is taken from the pre-built metadata CSV.

### MultiBypass140 FPS
Videos extracted at native FPS read from OpenCV (typically 25 fps for
laparoscopic videos). Step = fps for 1 Hz sampling.

### MultiBypass140 frame index mapping
The corrected annotation pickles are sampled at 1 fps, while extracted JPEGs
are named by raw video frame index. The preprocessor resolves this by using
`Original_frame_id` as the 0-based 1 fps sampled index when present, falling
back to `Frame_id - 1`, then mapping to `frame_{sampled_index * fps:06d}.jpg`.
The exported JSONL keeps both values in metadata as `sampled_index_1fps` and
`official_frame_id_1based`.
