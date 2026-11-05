# Train / validation split for the self-evolution runs

How the 15-task catalogue's `train` split was divided into an **experience stream**
(`data/<ds>/train/<task>.jsonl`) and a **validation set** (`data/<ds>/val/<task>.jsonl`),
why each decision was made, and what was verified. Everything here is produced by
`scripts/build_evolution_split.py` from two tracked manifests:

- `configs/splits/evolution_v1.yaml` — which operations are validation, per task tier, gate sizing
- `configs/splits/leakage_exclusions_v1.yaml` — operations that must never enter the stream

`data/` is gitignored, so these two files are the only reproducible record of the split.
The pre-split train file is kept untouched as `train/<task>_orig.jsonl`. `test/` was never
modified.

---

## 1. Setting

One `AgentState` is evolved on a **mixed stream** of all 15 tasks. After each episode the
agent may propose a `MetaAction`; a proposal is accepted only if it improves the state on
validation questions the agent has not evolved on. The final state is evaluated on the
untouched `test` split.

That makes validation an *instrument* that is queried hundreds of times per run, not a
one-off evaluation. Two properties follow:

1. **Validation footage must be unseen by the stream.** A frozen agent can look at a frame
   without consequence; an agent that persists state across episodes carries it forward.
2. **What matters is how many questions the gate runs**, not how many records sit in a
   folder. The stream has 855k records and a run will consume a few thousand; leaving
   records unused costs nothing. Withholding *operations* from the stream is the real cost.

---

## 2. Rules

### R1 — The unit is a surgical operation, never a record

Adjacent frames of one operation are near-duplicates. A record-level split would put the
agent's own training footage into validation and let a `MetaAction` that memorises one
operation pass the gate. Every operation is assigned whole.

### R2 — Datasets that share operations share one assignment

CholecT50 is annotated on Cholec80 footage: `cholect50/VIDnn` **is** `cholec80/videonn` **is**
`cholec80-CVS/videonn`. This was not taken from documentation; it was checked by
normalised cross-correlation of `VIDnn` frames against the same second of every one of the
80 Cholec80 videos. Seven probes each matched their own number at +0.88–0.99 with the
runner-up at +0.57–0.72. So `cholec80`, `cholec80-CVS` and `cholect50` receive one case-level
assignment. `heichole`, `pitvis` and `grasp` each carry two tasks on the same videos and are
handled the same way.

### R3 — Operations that appear in any task's `test` leave the stream

Five Cholec cases sit in CholecT50's train while being another task's test video:

| case | in train of | in test of |
|---|---|---|
| 51, 73, 74, 80 | cholect50 tool_det / triplet (73, 74 also tool_loc) | cholec80 phase, cholec80-CVS cvs |
| 75 | cholect50 tool_det / triplet | cholect50 tool_localization |

Harmless for a frozen agent; fatal for one that persists state. They are excluded from the
stream and from validation. `test` is left alone because published numbers depend on it.
Cases 68 and 70 are all that is left of `tool_localization` (originally 68/70/73/74/75), so
68 is pinned to train and 70 goes to validation with the rest of the CholecT50 tasks.

AutoLaparo Task3 (see §4) contributes 24 more exclusions: clips that pixel-match the
phase-recognition *test* videos.

### R4 — Every task has a validation set

In a mixed stream, a `MetaAction` can help one task and wreck another; cross-task
interference is the other face of the cross-task sharing under study. A task with no
validation is a place the gate cannot see damage. So no task withholds nothing — but the
amount withheld follows R5, and what a small validation set can be *used for* follows §3.

### R5 — Size is set by how many operations the gate needs, not by a percentage

A pooled gate needs enough *operations* to bootstrap over; questions beyond ~2–20 per
operation add little. Detectable effect saturates around 10 withheld operations per task
and keeps improving with more questions, so the recipe is: ~10 operations for a task that
has them, as many as it can spare otherwise, and more questions than a run needs (see
"prefix-balanced" below).

### R6 — Which operations: minimise train/val label divergence within structural strata

Strata: Cholec coverage classes **A** (all four tasks), **B** (cholec80 tasks only),
**C** (cholect50 tasks only) so both dataset sides get ~10 operations; MultiBypass140 by
centre (BBP = Bern, SBP = Strasbourg). Within a stratum, 4 000–6 000 candidate draws are
scored by total-variation distance between the train and validation answer distributions
and the best is kept.

This step is not cosmetic. A plain random draw put *gallbladder dissection* at 23 % of
train and 42 % of validation for `cholec80/phase_recognition` (TVD 0.208) — a gate that
would systematically favour anything helping that one phase. The chosen sets sit at
0.004–0.11.

### R7 — Validation files are prefix-balanced

Each file holds more questions than a run needs (200 for signal tasks, 100 for guards),
drawn one at a time: take the label furthest behind the train mix, and within it the
operation asked least so far. Any prefix — first 50, first 100 — is therefore as balanced
as the whole. How many to actually run is a compute decision that can be raised later
without re-splitting; nobody yet knows how large a typical `MetaAction` effect is.

---

## 3. How the gate reads the validation set

**One decision per proposal, on all validation questions of all tasks pooled**, with an
**operation-level bootstrap**: accept when the 90 % one-sided lower bound of the pooled gain
is above zero.

Two things about this are not optional:

- *Pooled, not per task.* Per task, the detectable effect is capped by that task's
  withheld operations (10 ops: 50 questions catch 28 % of +5 pp effects, 400 questions still
  only 52 %). Pooled over ~70 operations, 450 questions catch 73 % and 1 800 catch 91 %.
- *Bootstrap over operations, not questions.* A per-question test inflates the
  false-positive rate to 7–9 % — precisely on the `MetaAction`s that memorise one operation
  and flip all of its questions at once. Operation-level resampling holds it at ~5 %.

A pooled gain can hide a wreck (+6 pp on cholec80 averages away −30 pp on grasp), so every
task also carries a **regression veto**: reject if any task drops past a fixed margin. This
is the only place the two tiers differ:

| tier | withheld ops | questions | veto is read as |
|---|---|---|---|
| **signal** | ≥ 10 | 200 | its own operation bootstrap |
| **guard** | 1–5 | 100 | a threshold on the mean, wide enough that one odd operation cannot fire it alone |

Both the acceptance bound (90 %) and the veto margin are **experimental variables**, not
derived facts. Moving them changes what gets accepted far more than enlarging the
validation set does, and they should be revisited after the first few dozen proposals.

---

## 4. Per-dataset notes

**Cholec family** (cholec80 / cholec80-CVS / cholect50). 61 usable cases after R3.
Validation = 16 cases: A {2, 12, 13, 22, 27}, B {3, 9, 24, 30, 33}, C {32, 60, 62, 65, 70, 78}
→ 10 on the cholec80 side, 11 on the cholect50 side. `triplet_detection` has 385 answer
classes; 11 operations cannot match that distribution (TVD 0.11), so its contribution to
the gate should be aggregated at instrument or verb level.

**MultiBypass140.** 74 of 100 train videos are present (partial fold-0 export). 10 withheld,
stratified 3 BBP / 7 SBP.

**AutoLaparo.** Task 1 (phase) is 21 full videos; Task 3 (tool detection) is 1 800 frames
from 300 five-second clips cut from those *same* 21 videos, published with no
clip → video mapping. The two tasks therefore cannot follow R2 directly. The mapping was
recovered by pixel-matching each clip against all 83 225 Task 1 frames:

- Task 3's own split turned out to be by video (test clips land 51/51 on videos 17–21);
- 24 *train* clips match videos 15–21, the phase **test** videos — excluded (R3).
  clip211–227 is an unbroken run of 17 on video16;
- 41 train clips match the phase validation videos 05/08/13 — sent to validation with them.
  Three unbroken runs (clip105–115, 146–159, 201–210) are the evidence; single-clip margins
  are small.

Because a mis-assigned clip only makes a guard slightly optimistic, both AutoLaparo tasks
are guards. This assignment could not be tolerated on a signal task.

This dataset also had a data bug: every Task 1 frame was stored with R and B swapped
(mean RGB 78/103/148, blue-dominant). Repaired by `scripts/fix_autolaparo_rgb.py`; the
broken store is kept at `AutoLaparo_Task1/frames_bgr_broken/`. All autolaparo
phase-recognition numbers produced before 2026-08-25 were measured on miscoloured input.

**GRASP.** 8 operations in total; 2 withheld (CASE004, CASE014). Guard only.

**HeiChole.** 12 operations; 4 withheld (Hei-Chole 4, 8, 15, 19), shared by
`action_recognition` and `skill_assessment`. The latter has 36 records in total, so its
validation is 12 questions — a guard in name only.

**cholect50/tool_localization.** One validation operation (VID70). A collapse detector,
never a lone veto.

Two tasks show TVD ≈ 1 by construction: `tool_localization` answers with boxes and
`skill_assessment` with a five-dimensional ordinal vector, so every record is its own
class. Their operations were chosen by what was left over.

---

## 5. Result

| dataset · task | tier | train ops | val ops | train | val |
|---|---|---:|---:|---:|---:|
| cholec80 · phase_recognition | signal | 33 | 10 | 73 073 | 200 |
| cholec80-CVS · cvs_assessment | signal | 33 | 10 | 31 107 | 200 |
| cholect50 · tool_detection | signal | 29 | 11 | 60 576 | 200 |
| cholect50 · triplet_detection | signal | 29 | 11 | 54 521 | 200 |
| multibypass140 · phase_recognition | signal | 64 | 10 | 375 200 | 200 |
| autolaparo · phase_recognition | guard | 11 | 3 | 44 665 | 100 |
| autolaparo · tool_detection | guard | 162 clips | 41 clips | 972 | 100 |
| cataracts · tool_detection | guard | 20 | 5 | 16 781 | 100 |
| pitvis · phase_recognition | guard | 15 | 5 | 60 492 | 100 |
| pitvis · tool_detection | guard | 15 | 5 | 60 492 | 100 |
| heichole · action_recognition | guard | 8 | 4 | 20 047 | 100 |
| heichole · skill_assessment | guard | 8 | 4 | 24 | 12 |
| grasp · phase_recognition | guard | 6 | 2 | 55 156 | 100 |
| grasp · tool_detection | guard | 6 | 2 | 1 717 | 100 |
| cholect50 · tool_localization | guard | 1 | 1 | 243 | 100 |
| **total** | | | | **855 066** | **1 912** |

Excluded for leakage: 18 820 records. Withheld but never asked: ~198 000 records (they
belong to validation operations and are simply out of reach).

---

## 6. Verification

An independent check (`scripts/verify_evolution_split.py`, reads only the files on disk and the
two manifests) confirms, for all 15 tasks:

1. `train ∪ val ⊆ orig` by record id, `train ∩ val = ∅`, counts add up.
2. At operation level across **all** tasks and datasets (Cholec family canonicalised):
   no operation is in any task's train and any task's validation; no operation is in any
   task's train and any task's test.
3. The five excluded cases appear in no train and no validation file; 68 is in train, 70
   is in validation for all three CholecT50 tasks.
4. AutoLaparo: the 24 test-leak clips are absent from train and validation; the 41
   validation clips are exactly the validation file and absent from train; train clips are
   all in the official 001–227 range; test clips (228–300) are untouched.
5. Validation operations on disk equal the manifest, dataset by dataset.
6. Every media path referenced by a validation question exists.
7. AutoLaparo Task 1 frames are red-dominant (channel fix in place); all 30 loader-visible
   files exist.

Rebuilding is byte-idempotent: running the build twice leaves every output unchanged.

---

## 7. Known limits

- The AutoLaparo clip → video assignment is a pixel-matching heuristic. Block structure
  makes it credible; individual clips are not provable. It is confined to guard tasks.
- `tool_localization` has one validation operation; `skill_assessment` has 12 questions.
  Neither can support a decision on its own.
- The gate's acceptance bound and veto margin are settings, not results.
- The typical size of a `MetaAction` effect is unknown. If evolution appears to stall,
  raising the number of questions run (the files already hold 100–200) should be tried
  before concluding the agent has plateaued.
