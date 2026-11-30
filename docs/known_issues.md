# Known issues and deviations from the paper

This page lists everything we found while checking the release against the paper's own
inputs, logged model requests and metric files (arXiv:2611.11437, v2). Items 1–3 change what
a reproduction measures; the rest are notes on protocol details and code paths that do not
affect reported numbers.

## 1. PitVis: images and labels are one second scale apart

PitVis annotations give one row per **second** of video. The preprocessing used for the paper
read that second `s` as a **frame index** at 24 fps, so each record carries the label of second
`s` but the image `frame_{s:06d}.jpg`, which is at second `s/24`. All PitVis records are
affected (1,155 phase + 1,155 tool-detection test records; 50 + 50 in SurgKnowBench-Hard). The
paper's PitVis phase and tool-detection numbers were measured on these pairs.

`scripts/preprocess/preprocess_pitvis*.py` reproduce the paper files exactly by default, so they
match the checksums in `data/manifests/`. With `--align-frames-to-seconds` they attach the frame
of the labelled second instead (`frame = 24 × s`). Record ids, labels and the one-record-per-24-s
sampling stay the same, so the hard-set ids still apply.

## 2. AutoLaparo phase: red and blue channels were swapped

The AutoLaparo Task 1 frame store that the paper's phase-recognition runs read had the R and B
channels swapped (the frames look blue/purple). The task records are not affected, only the
images. The release does not contain the script that built that frame store, nor the
`metadata.csv` files that `preprocess_autolaparo.py` and `preprocess_heico.py` read; they were
prepared separately from the official downloads. Frames extracted with correct colours can give
AutoLaparo phase numbers that differ from the paper. AutoLaparo tool detection (Task 3 images)
is not affected.

## 3. Stage I task wording was not uniform across runs

The Stage I runs were made over several weeks while the answer-format sentences of some task
templates were revised. Comparing every logged Stage I request with the template history shows
that 32.4% of the 6.40 M Stage I requests (17 models × 376,602 episodes) used the wording now in
`data/<dataset>/templates/`; the rest used earlier revisions. Runs that were resumed after a
revision mix two wordings within one model–dataset cell (55 of 323 cells).

| Model | Stage I requests with the current wording |
|---|---:|
| Claude-Haiku-4.5, GPT-4o-mini | 98% |
| HuatuoGPT-Vision-34B, InternVL3-14B, Lingshu-32B | 57–61% |
| InternVL2.5-26B / 78B | 18.5% |
| all other open-weight models | 13–15% |

The revisions differ only in the answer-format instructions at the end of a template (for
example "Output only the label text." versus an explicit JSON answer shape); the task question,
label list and images are the same. Open-weight models ran with schema-constrained decoding
(vLLM guided JSON), so their output structure was enforced either way. The earlier revisions are
kept in [`paper_stage1_templates/`](paper_stage1_templates/) (`r0` earliest, then `r1`; `r1b` is
one CVS variant). The release uses the current wording everywhere. Stage II requests reproduce
byte for byte (item 9).

## 4. The perceive-only (C1) runs used an earlier harness

The four C1 runs reported in App. E.3 (InternVL2.5-8B, Qwen2.5-VL-72B, Qwen3-VL-32B, Lingshu-32B,
run 25–29 April 2026) used an earlier revision of the system prompt and tool descriptions,
before the plan-loop reasoning prompt was added. The release runs C1 with the same harness as
C2 and C2R, minus the retrieve tool, so those four C1 numbers are not reproduced exactly.

## 5. Stage I and Stage II use different frame budgets

Stage I gives multi-frame tasks (CVS, skill) up to 16 frames (6 for HuatuoGPT-Vision-34B and 8
for InternVL2.5-78B, set by context length; `max_frames` in `configs/agents/`). Stage II gives
every model at most 4 frames (`--max-frames 4`). Stage I → Stage II differences on CVS and skill
therefore mix the effect of tools with the change in visual input.

## 6. SurgWiki case records overlap test videos across datasets

Case-record chunks are built only from training splits, per dataset. Across datasets this does
not hold: CholecT50 videos VID51/73/74/80 (208 chunks) are Cholec80 / Cholec80-CVS test videos,
and VID75 (8 chunks) is the CholecT50 tool-localization test video.

## 7. SurgWiki index

The SurgWiki source documents (textbooks, guidelines, StatPearls, SurgLaVi tutorial clips) are
not redistributed, and no index is shipped. The build pipeline is in `surgagent/knowledge_base/`
and `scripts/knowledge_base/`, but it has not been re-run end-to-end for this release. The
paper's retrieval ablations are available as conditions: SurgWiki-Open (Tab. 25) as `C2-Open`,
the retrieve budgets k = 1 and 3 as `C2-Budget1` / `C2-Budget3`, and C2 without the
case_record source as `C2-NoCase`.

## 8. Not included

- E.4 state-of-the-art reference numbers (taken from the literature; no script).
- Rebuttal-period analyses run outside this code base: matched no-tool runs, specialised
  perception backends, tool-budget sweeps, answer-flip rates, knowledge-source removal.

## 9. What was checked, and how closely it matches

- **Stage II requests.** Requests rendered by this code (system prompt, tool descriptions,
  task text, label lists, images) are byte-identical to the logged paper requests in every case
  checked: all 17 dataset–task pairs (two episodes each) for C2 with seven backbones
  (Qwen3-VL-32B, Qwen2.5-VL-7B, InternVL2.5-8B, Pixtral-12B, Gemma-3-27B, MedGemma-27B, Lingshu-32B) and C2R with
  all four C2R backbones, including the per-family grounding contracts for tool localization.
  The check runs `scripts/run_batch.py` against a mock OpenAI-compatible server.
- **Metrics.** Re-scoring the paper's saved outputs with this code reproduces 637 of 638
  metric files exactly. The exception is one archived file (Claude-Haiku-4.5, MultiBypass140,
  Stage II no-tool) that was written before its last episode finished: n = 49 and 6.12%
  accuracy in the archive, n = 50 and 6.00% when re-scored.
- **Tables.** `build_c0_breakdown_tables.py` and `build_c2_hard_breakdown_tables.py`
  regenerate their archived tables byte for byte.
- **SurgKnowBench-Hard.** `scripts/build_hard_from_ids.py` rebuilds all 17 hard files
  byte-identically (SHA-256) from the full test files.
- **Preprocessing.** The CholecT50 (tool detection, tool localization, triplet), HeiChole
  (action, skill × 3) and HeiCo builders regenerate the paper's test files byte for byte from
  the raw annotations. The other 11 files were checked for record format only, because their
  raw annotations were not available on the checking machine.

## 10. Code paths that do not affect reported numbers

- `SurgEnv.compute_outcome_reward` scores the last tool output by substring match when an
  episode ends without a submission. Environment reward is not used by any reported metric; fix
  this before using the reward for training.
- `benchmarks/metrics.py`: `_quadratic_weighted_kappa` returns 1.0 when all ground truths and
  predictions share one value (never triggered in the paper's evaluations), and
  `compute_per_key_spearman` uses the tie-unaware formula (skill Spearman is not reported).
- GPT-4o-mini ran Stage I with `max_tokens=1024` (`run_stage1.sh` sets this); all other models
  used 2048.
