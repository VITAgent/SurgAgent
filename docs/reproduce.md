# Reproducing the paper

This walks through rebuilding SurgKnowBench from the public datasets, running Stage I and
Stage II, and producing the paper's metrics, tables and confidence intervals. Read
[`known_issues.md`](known_issues.md) first: it lists where the paper's runs differ from what
this code does by default.

All commands run from the repository root. Paths are relative to it.

## 0. Environment

The paper used Python 3.10, PyTorch 2.8 (CUDA 12.8), Transformers 4.57 and vLLM 0.11.0 on
NVIDIA A100 80 GB GPUs.

```sh
python -m venv .venv && source .venv/bin/activate
pip install -e '.[openai,anthropic,vllm,parallel,kb]'   # Stage I + Stage II
pip install -e '.[kb-ingest]'                           # only to rebuild SurgWiki
```

The `perceive` tool runs SAM 2 (`facebook/sam2-hiera-base-plus`) through Transformers on the
local GPU. API models need `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` (see `.env.example`).

## 1. Build SurgKnowBench

We do not distribute task records or media. Download each dataset from its provider (links
and licenses in the paper, App. G) and place it under `data/<dataset>/` as listed below. The
builders write `data/<dataset>/test/<task>.jsonl`. Label spaces and task templates are tracked
in `data/<dataset>/{labels,templates}/`, and the builders never overwrite them.

| Dataset | Inputs under `data/` | Frames | Build | Checked |
|---|---|---|---|---|
| Cholec80 | `cholec80/phase_annotations/videoNN-phase.txt` | `extract_cholec80_frames.py` | `preprocess_cholec80.py` | format |
| Cholec80-CVS | `cholec80-CVS.xlsx` (frames: Cholec80) | — | `preprocess_cholec80cvs.py --xlsx <file>` | format |
| CholecT50 | `cholect50/{labels,videos}/`, `cholect50-challenge-val/labels/` | shipped as frames | `preprocess_cholect50.py --source data/cholect50 --output-root data` | **byte-identical** |
| HeiChole | `heichole/Annotations/{Action,Phase,Skill}/` | `extract_heichole_frames.py` | `preprocess_heichole.py --source-dir data/heichole --output-root data` | **byte-identical** |
| MultiBypass140 | `multibypass140/multibypass06_corrected/labels/` | `extract_multibypass140_frames.py` | `preprocess_multibypass140.py` | format |
| AutoLaparo (phase) | `autolaparo/AutoLaparo_Task1/{train,val,test}/metadata.csv` + frames ¹ | ¹ | `preprocess_autolaparo.py` | format |
| AutoLaparo (tools) | `autolaparo/AutoLaparo_Task3/{imgs,masks}.zip` | `extract_autolaparo_task3.py` | `preprocess_autolaparo_tool_detection.py` | format |
| HeiCo | `heico/{train,test}/metadata.csv` + frames ¹ | ¹ | `preprocess_heico.py` | **byte-identical** |
| GraSP | `grasp/GraSP/GraSP_1fps/` (annotations + frames) | shipped as frames | `preprocess_grasp.py`, `preprocess_grasp_tool_detection.py` | format |
| PitVis | `pitvis/annotations_NN.csv`, `pitvis/video_NN.mp4` | `extract_pitvis_frames.py` | `preprocess_pitvis.py`, `preprocess_pitvis_tool_detection.py` ² | format |
| Cataract-101 | `videos.csv`, `annotations.csv`, videos | `extract_cataract101_frames.py` | `preprocess_cataract101.py --videos-csv … --annotations-csv …` | format |
| CATARACTS | `cataracts/ground_truth.zip`, `cataracts/videos.zip` | `extract_cataracts_frames.py` | `preprocess_cataracts.py` | format |

All scripts live in `scripts/preprocess/`. Each takes `--help`. Unless shown otherwise,
`--data-root data --output-root data` is the default. "Checked" says how each builder was
compared with the paper's files: **byte-identical** means it regenerated them byte for byte
from raw annotations; *format* means the record format matched, but the raw annotations were not
available on the checking machine.

¹ The AutoLaparo Task 1 and HeiCo `metadata.csv` files and frame stores were prepared outside
this repository (known issue 2).
² Pass `--align-frames-to-seconds` for correctly aligned PitVis images (known issue 1). The
default reproduces the paper's files.

Then materialize SurgKnowBench-Hard from the released id list. Check every task file against
the paper's SHA-256 checksums:

```sh
python scripts/build_hard_from_ids.py --data-path data --verify
python tools/data_registry.py verify --root data
```

`data/splits/surgknowbench_hard_ids.jsonl` holds the 952 hard episode ids. They were selected
once from Stage I panel scores (`scripts/build_stage1_hard_subset.py`,
`scripts/build_final_hard_subset.py`, [`hard_subset_construction.md`](hard_subset_construction.md)).
HeiChole skill in the hard set pools the whole-video, Calot and dissection segments (12 each).
All of them are scored with the skill prompt.

## 2. Stage I: zero-shot, no tools (full test split)

Open-weight models: serve each one with the paper's vLLM settings, then run all 19
dataset–task pairs.

```sh
scripts/reproduce/serve_vllm.sh qwen3_vl_32b_instruct 8009 &          # wait until it is up
scripts/reproduce/run_stage1.sh qwen3_vl_32b_instruct http://127.0.0.1:8009/v1
```

API models: `scripts/reproduce/run_stage1.sh claude_haiku_4_5` and
`scripts/reproduce/run_stage1.sh gpt_4o_mini`. For lower cost on the 376,602 episodes, the
paper's batch-API runners are `scripts/run_openai_batch_loop.py` and
`scripts/run_claude_batch_loop.py`.

Model tags are the names in `configs/agents/`, without the `vllm_` prefix. Outputs go to
`results/v0/no_tool/<model>_<dataset>_test.jsonl`. Re-running resumes and skips finished
episodes. `MAX_TASKS=5` makes a quick smoke run.

## 3. Stage II: agentic evaluation on SurgKnowBench-Hard

**SurgWiki.** C2 and C2R need the SurgWiki index: the Qdrant collection `surgagent_kb_v2` with
its BM25 sidecar, jina-embeddings-v4 query encoder and jina-reranker-v2. Point `QDRANT_URL` at a
Qdrant server holding it, or build it locally under
`surgagent/knowledge_base/data/derived/kb_v2/output/index/`. The BM25 sidecar
(`bm25_tokens.json`) must be in that directory or in `SURGAGENT_KB_INDEX_PATH`; a populated
collection without it is rejected. The build pipeline
(`scripts/parse_all_guidelines.py` → `scripts/rebuild_kb.py`, with tutorial-video and
case-record chunks from `scripts/knowledge_base/`) is described in
[`../surgagent/knowledge_base/README.md`](../surgagent/knowledge_base/README.md). Source
documents are not redistributed (known issue 7).

```sh
export QDRANT_URL=http://127.0.0.1:6333
scripts/reproduce/run_stage2.sh qwen3_vl_32b_instruct C2 http://127.0.0.1:8009/v1   # main setting
scripts/reproduce/run_stage2.sh qwen3_vl_32b_instruct C1 http://127.0.0.1:8009/v1   # perceive only
scripts/reproduce/run_stage2.sh qwen3_vl_32b_instruct C2R http://127.0.0.1:8009/v1  # retrieve only
```

These are the paper's settings: V1 perception backend (SAM 2), reasoning and the plan-loop
prompt on, at most 4 frames, temperature 0, `max_tokens` 2048. Tool budgets are enforced by the
environment: `perceive` 2 calls (3 for multi-frame), `retrieve` 2 per source type, near-duplicate
queries rejected. The paper ran C2 for 16 backbones (all but HuatuoGPT-Vision-34B), and C1 and
C2R for InternVL2.5-8B, Qwen2.5-VL-72B, Qwen3-VL-32B and Lingshu-32B. Outputs go to
`results/v0/{c2,c1,c2r}/`.

## 4. Scores

```sh
scripts/reproduce/evaluate.sh stage1                   # -> eval_results/v0/no_tool/
scripts/reproduce/evaluate.sh stage2 no_tool c2 c1 c2r # -> eval_results_hard/v0/<cond>/
```

`stage2 no_tool` scores the Stage I outputs on the hard ids (Stage I side of Tab. 3, panel A).
Only episodes in the selected split are scored. Metric definitions are in App. C.5 and
`benchmarks/metrics.py`.

## 5. Tables and statistics

```sh
python scripts/build_c0_breakdown_tables.py          # Stage I per-dataset breakdowns
python scripts/build_c0_full_suite_summary.py        # Stage I summary
python scripts/build_c0_baselines.py                 # Random / Majority rows
python scripts/build_c2_hard_breakdown_tables.py     # Stage II per-dataset breakdowns
python scripts/build_c0c2_hard_tables.py             # Stage I vs Stage II on the hard set

# Video-clustered bootstrap CIs, rank distributions, BH-FDR significance (Tab. 2, App. E):
python scripts/stats/compute_per_video_scores.py
python scripts/stats/clustered_bootstrap.py
python scripts/stats/format_stage1_table.py
python scripts/stats/emit_latex_tables.py
# Paired Stage II tool effect (C2 vs no tool):
python scripts/stats/compute_tool_effect_per_video.py
python scripts/stats/tool_effect_bootstrap.py
```

The table scripts read `eval_results/` and `eval_results_hard/`; the statistics scripts read
`results/v0/` and write to `results/v0/stage1_stats/`.

Retrieval quality (App. D.3, E.6): `scripts/build_retrieval_annotation.py` builds the expert
annotation sheet from C2 trajectories, `scripts/llm_judge_backend.py` runs the GPT-5 judge on
the same rubric, and `scripts/analyze_backend_annotations.py` computes agreement, AUROC and
Precision@1.
