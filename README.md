# How to "train" a surgeon? SurgKnowBench · SurgAgentGym · SurgWiki

Official code for **How to "train" a surgeon? Benchmarking generalist agents in surgical scene
understanding** (NeurIPS 2026, Track on Evaluations and Datasets).
[arXiv:2611.11437](https://arxiv.org/abs/2611.11437) · [project page](https://vitagent.github.io/)

The paper evaluates general-purpose multimodal LLMs (MLLMs) on surgical scene understanding in
two stages:

| Stage | Question | What this repository provides |
|---|---|---|
| **I. Direct inference** | What do pretrained MLLMs already understand about surgery? | **SurgKnowBench**: 11 public datasets harmonized into 7 tasks; 376,602 test samples; zero-shot evaluation of 17 MLLMs (Sec. 2) |
| **II. Agentic evaluation** | Can a generalist agent improve at inference time by searching knowledge and grounding visual evidence, without surgical training? | **SurgAgentGym**: tool-mediated environment with `perceive()` and `retrieve()` over **SurgWiki**; evaluation on **SurgKnowBench-Hard** (952 samples) with 16 backbones (Sec. 3–4) |

We release code, configurations and the SurgKnowBench-Hard sample ids. The source datasets and
knowledge sources are not redistributed. Obtain them from their providers under their own
licenses (App. G); the pipelines here rebuild the benchmark from them.

## SurgKnowBench

Seven tasks in three domains:

| Domain | Task | Metric |
|---|---|---|
| Spatial recognition | tool detection | macro-F1 |
| | triplet detection ⟨instrument, verb, target⟩ | macro-F1 over full triplets |
| | tool localization | F1@0.5, Hungarian-matched and label-constrained |
| Temporal reasoning | phase recognition | accuracy |
| | action recognition | macro-F1 |
| Workflow assessment | critical view of safety (CVS) | mean per-criterion accuracy, quadratic-weighted κ |
| | skill (GOALS: holistic, Calot phase, dissection phase) | MAE, quadratic-weighted κ |

Datasets (Tab. 1):

| Dataset | Procedure | Tasks | Samples | Hard |
|---|---|---|---:|---:|
| Cholec80 | lap. cholecystectomy | phase | 42,098 | 50 |
| CholecT50 | lap. cholecystectomy | tool, triplet, localization | 16,722 | 220 |
| Cholec80-CVS | lap. cholecystectomy | CVS | 96 | 96 |
| HeiChole | lap. cholecystectomy | action, skill | 36,137 | 86 |
| MultiBypass140 | lap. Roux-en-Y gastric bypass | phase | 171,633 | 50 |
| AutoLaparo | lap. hysterectomy | phase, tool | 28,491 | 100 |
| HeiCo | lap. colorectal resection | phase | 4,057 | 50 |
| GraSP | robotic radical prostatectomy | phase, tool | 44,022 | 100 |
| PitVis | endoscopic pituitary surgery | phase, tool | 2,310 | 100 |
| Cataract-101 | cataract surgery | phase | 12,503 | 50 |
| CATARACTS | cataract surgery | tool | 18,533 | 50 |
| **Total** | 7 procedures | 7 tasks | **376,602** | **952** |

SurgKnowBench-Hard was selected from the Stage I predictions of an open-source model panel
(App. C.4). Its ids are in `data/splits/surgknowbench_hard_ids.jsonl`.

## SurgAgentGym and SurgWiki

An agent sees the task prompt and the visual input. At each step it either calls a tool or
submits an answer, which is checked against the task's answer contract.

- **`perceive(frame, granularity)`** returns query-free, class-agnostic region proposals from SAM 2
  (`facebook/sam2-hiera-base-plus`), drawn as a numbered Set-of-Mark overlay. Budget: 2 calls
  (3 for multi-frame tasks); duplicates are rejected.
- **`retrieve(query, knowledge_type, source_type)`** searches SurgWiki within one source type
  (`guideline`, `textbook`, `tutorial_video`, `case_record`). It returns the best evidence chunk
  with its provenance and relevance score. Budget: 2 calls per source type; near-duplicate
  queries are rejected.
- **`submit(answer)`** ends the episode.

**SurgWiki** is a closed, provenance-tracked surgical knowledge base. It holds 74,315 chunks:
37,672 text, 35,951 tutorial-video and 692 case-record. The sources are surgical textbooks,
clinical guidelines, narrated tutorial videos and training-split case records. Search is
hybrid: BM25 plus jina-embeddings-v4 dense retrieval, fused and reranked
(jina-reranker-v2), behind a source-level filter (Sec. 3.1, App. D.3).

Tool conditions in `configs/conditions/`:

| Condition | Tools | Used for |
|---|---|---|
| `C0` | none (single-shot answer) | Stage I |
| `C2` | `perceive` + `retrieve` + `submit` | Stage II (main setting) |
| `C1` | `perceive` + `submit` | tool ablation (App. E.3) |
| `C2R` | `retrieve` + `submit` | tool ablation (App. E.3) |

## Models

Configs for all evaluated models are in `configs/agents/`. Open-weight models are served with
vLLM; the paper's flags are in `scripts/reproduce/serve_vllm.sh`.

| Group | Models |
|---|---|
| Proprietary | GPT-4o-mini, Claude-Haiku-4.5 |
| Open-source < 10B | InternVL2.5-8B, Qwen2.5-VL-7B-Instruct, Qwen3-VL-8B-Instruct, Qwen3-VL-8B-Thinking |
| Open-source 10–30B | Pixtral-12B-2409, InternVL3-14B, InternVL2.5-26B, Gemma-3-27B-it |
| Open-source > 30B | Qwen2.5-VL-32B-Instruct, Qwen3-VL-32B-Instruct, Qwen2.5-VL-72B-Instruct, InternVL2.5-78B |
| Medical | Lingshu-32B, MedGemma-27B-it, HuatuoGPT-Vision-34B (Stage I only) |

## Install

```sh
git clone https://github.com/VITAgent/SurgAgent.git && cd SurgAgent
python -m venv .venv && source .venv/bin/activate
pip install -e '.[openai,toolbox]'                       # environment, API agents, evaluation
pip install -e '.[openai,anthropic,vllm,parallel,kb]'    # everything used for the paper runs
```

Python 3.10–3.12. The paper runs used vLLM 0.11.0, PyTorch 2.8 and Transformers 4.57 on
NVIDIA A100 80 GB GPUs. To check an install without data or models:

```sh
python -c "import envs, surgagent; e = surgagent.make('SurgAgentGym/SurgAgentGymEnv-v0', condition='C1', visual_config='V0'); print(sorted(e._resolved_tool_names())); e.close()"
python -m pytest -q
```

## Reproducing the paper

[`docs/reproduce.md`](docs/reproduce.md) walks through each step:

1. **Build SurgKnowBench** from the original datasets (`scripts/preprocess/`). Then materialize
   SurgKnowBench-Hard from the released ids (`scripts/build_hard_from_ids.py`). Check every task
   file against the paper's checksums: `python tools/data_registry.py verify --root data`.
2. **Stage I.** `scripts/reproduce/serve_vllm.sh <model>`, then
   `scripts/reproduce/run_stage1.sh <model> <base_url>`.
3. **Stage II.** `scripts/reproduce/run_stage2.sh <model> C2 <base_url>`, plus `C1` / `C2R` for
   the tool ablation.
4. **Scores, tables, statistics.** `scripts/reproduce/evaluate.sh`, `scripts/build_*_tables.py`,
   and `scripts/stats/` for video-clustered bootstrap CIs and BH-FDR tests.

Read [`docs/known_issues.md`](docs/known_issues.md) before comparing numbers. It lists where the
paper's runs differ from this code's defaults (PitVis frame alignment, AutoLaparo colour
channels, Stage I prompt revisions) and how closely the release was checked against the paper's
logged requests and metric files.

## Evaluating a new model

Add an agent config under `configs/agents/`, using an existing `vllm_*.yaml` or API config as a
template. Serve the model, then run the same scripts:

```sh
scripts/reproduce/run_stage1.sh <your_tag> http://127.0.0.1:8000/v1
scripts/reproduce/run_stage2.sh <your_tag> C2 http://127.0.0.1:8000/v1
scripts/reproduce/evaluate.sh stage1 && scripts/reproduce/evaluate.sh stage2
```

## Repository layout

| Path | Contents |
|---|---|
| `envs/surgagentgym/` | SurgAgentGym environment, `perceive` and `retrieve` tools |
| `surgagent/` | Core interfaces, agent adapters and answer contracts, runners, perception backend, SurgWiki retrieval and ingestion |
| `benchmarks/` | SurgKnowBench loading, evaluator, metrics |
| `configs/` | Agents, tool conditions, visual backends, retrieval settings |
| `data/` | Task templates, label spaces, hard-set ids, checksum manifests. Built data goes here and stays untracked |
| `scripts/preprocess/` | Dataset → SurgKnowBench builders and frame extraction |
| `scripts/reproduce/` | vLLM serving, Stage I / II runs, scoring |
| `scripts/stats/`, `scripts/build_*` | Statistics and paper tables |
| `scripts/knowledge_base/`, `scripts/rebuild_kb.py` | SurgWiki construction |
| `tools/` | Checksum verification, repository checks |
| `docs/` | Reproduction guide, known issues, data versions, design notes |

## License

The code is released under [CC BY-NC 4.0](LICENSE) (App. G). Each source dataset keeps its
original license; most are non-commercial (App. G lists them with access links). Models used at
run time carry their own licenses: SAM 2 is Apache-2.0, the jina retrieval models are
non-commercial, and each evaluated MLLM follows its model card. The artifacts are intended for
research evaluation, not clinical decision-making.

## Citation

```bibtex
@inproceedings{zhang2026train,
  title     = {How to ``train'' a surgeon? Benchmarking generalist agents in surgical scene understanding},
  author    = {Zhang, Gengyuan and Han, Xiao and Zhou, Shijie and Koukash, Abdullah and Wu, Jingpei and
               Gu, Jindong and Zhu, Yuqicheng and Navab, Nassir and Tresp, Volker},
  booktitle = {Advances in Neural Information Processing Systems (Track on Evaluations and Datasets)},
  year      = {2026},
  note      = {arXiv:2611.11437}
}
```
