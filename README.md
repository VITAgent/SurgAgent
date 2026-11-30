<div align="center">

<h1>How to “train” a surgeon?</h1>
<h3>Benchmarking Generalist Agents in Surgical Scene Understanding</h3>

<p>
  <b>SurgKnowBench</b> &nbsp;·&nbsp; <b>SurgAgentGym</b> &nbsp;·&nbsp; <b>SurgWiki</b>
</p>

<p>
  <a href="https://vitagent.github.io/"><b>🌐 Project Page</b></a> &nbsp;•&nbsp;
  <a href="https://arxiv.org/abs/2611.11437"><b>📄 Paper</b></a> &nbsp;•&nbsp;
  <a href="https://gengyuanmax.github.io/surgeon/poster/"><b>🖼️ Poster</b></a> &nbsp;•&nbsp;
  <a href="#results"><b>🏆 Leaderboard</b></a> &nbsp;•&nbsp;
  <a href="docs/reproduce.md"><b>📖 Reproduction Guide</b></a>
</p>

<p>
  <a href="https://arxiv.org/abs/2611.11437"><img src="https://img.shields.io/badge/arXiv-2611.11437-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://vitagent.github.io/"><img src="https://img.shields.io/badge/Project-Page-0e6b65.svg" alt="Project Page"></a>
  <a href="https://gengyuanmax.github.io/surgeon/poster/"><img src="https://img.shields.io/badge/NeurIPS-Poster-1d5fbf.svg" alt="Poster"></a>
  <img src="https://img.shields.io/badge/NeurIPS%202026-Evaluations%20%26%20Datasets-6b4ea8.svg" alt="NeurIPS 2026 Evaluations & Datasets Track">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg" alt="License: CC BY-NC 4.0"></a>
  <img src="https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776ab.svg?logo=python&logoColor=white" alt="Python 3.10–3.12">
</p>

<p>
  <a href="https://gengyuanmax.github.io/">Gengyuan Zhang</a><sup>1,2*</sup>&nbsp; Xiao Han<sup>1†</sup>&nbsp; <a href="https://jerryplain.github.io/">Shijie Zhou</a><sup>3†</sup>&nbsp; Abdullah Koukash<sup>1†</sup>&nbsp; Jingpei Wu<sup>1,6</sup><br>
  <a href="https://jindonggu.github.io/">Jindong Gu</a><sup>4</sup>&nbsp; <a href="https://zhuyuqicheng.github.io/">Yuqicheng Zhu</a><sup>5</sup>&nbsp; <a href="https://www.cs.cit.tum.de/camp/members/cv-nassir-navab/">Nassir Navab</a><sup>2,3</sup>&nbsp; <a href="https://www.dbs.ifi.lmu.de/~tresp/">Volker Tresp</a><sup>1,2</sup>
</p>

<p>
  <sup>1</sup>LMU Munich&nbsp; <sup>2</sup>MCML&nbsp; <sup>3</sup>TU Munich&nbsp; <sup>4</sup>University of Oxford&nbsp; <sup>5</sup>University of Stuttgart&nbsp; <sup>6</sup>relAI<br>
  <sub><sup>*</sup>Project lead &nbsp; <sup>†</sup>Equal contribution</sub>
</p>

<a href="https://gengyuanmax.github.io/surgeon/poster/"><img src="docs/assets/poster_storyline.png" alt="The paper at a glance: motivation, evaluation with SurgAgentGym, takeaway" width="92%"></a>

<p><sub><b>The paper at a glance</b> (from our <a href="https://gengyuanmax.github.io/surgeon/poster/">NeurIPS 2026 poster</a>): from the <b>motivation</b>, through the
<b>evaluation</b> of generalist agents in SurgAgentGym, to the <b>takeaway</b>. <a href="https://gengyuanmax.github.io/surgeon/poster/">See the full poster →</a></sub></p>

</div>

---

## 🔥 News

- **`2026.11`** 🎉 Code for SurgKnowBench, SurgAgentGym and SurgWiki is released.
- **`2026.11`** 📄 Our paper is accepted to the **NeurIPS 2026 Track on Evaluations and Datasets** and is available on [arXiv](https://arxiv.org/abs/2611.11437).

## 💡 Motivation

> *Generalist agents can prove the Riemann hypothesis (soon). But can they **understand expert
> surgical tasks** in the real world?*

Surgical data are scarce and hard to share, so the usual recipe of large-scale pretraining plus
domain fine-tuning does not transfer easily. Human trainees learn differently: they look closely
at the scene and look things up in references, demonstrations and prior cases. We ask whether
general-purpose MLLM agents can do the same, in two steps:

| | Question | Gap | In this repository |
|---|---|---|---|
| **1 · Understand** | What does an MLLM know about surgery? | knowledge gap | **Stage I**: zero-shot evaluation on SurgKnowBench |
| **2 · Solve** | Do MLLM agents know how to solve it? | epistemic gap | **Stage II**: agents with tools in SurgAgentGym, searching SurgWiki |
| 3 · Evolve | Can MLLM agents improve themselves? | — | ongoing work |

## 📦 What's Inside

- **🩺 SurgKnowBench.** A diagnostic benchmark that harmonizes **11 public surgical datasets**
  over **7 procedures** into **7 tasks** in three domains: spatial recognition, temporal reasoning
  and workflow assessment. It has **376,602** test samples, plus **SurgKnowBench-Hard**: 952
  samples that a panel of open-source models found difficult.
- **🤖 SurgAgentGym.** A controlled, tool-mediated environment where generalist MLLM agents use
  a **visual grounding tool** (SAM 2) and a **bounded knowledge-search tool**. Every tool call and
  observation is logged, so the agent's evidence trail can be inspected.
- **📚 SurgWiki.** A closed, provenance-tracked multimodal surgical knowledge base: **74,315
  chunks** from textbooks, clinical guidelines, narrated tutorial videos and case records.
- **📊 17 MLLMs evaluated**: proprietary, open-source (7B–78B) and medical-domain models, with
  video-clustered bootstrap CIs and BH-FDR significance tests.

## 🧭 How It Works

| | Stage I: direct inference | Stage II: agentic evaluation |
|---|---|---|
| **Data** | SurgKnowBench (376,602 samples) | SurgKnowBench-Hard (952 samples) |
| **Model** | MLLM answers directly; no tools | MLLM agent in SurgAgentGym |
| **Question** | What surgical competence is already there? | Can seeing + searching close the gap? |
| **Backbones** | 17 | 16 |

In SurgAgentGym the agent either calls a tool or submits an answer at each step. The environment
validates every call against the tool schema and enforces budgets:

| Tool | Returns | Budget |
|---|---|---|
| 👁️ `perceive(frame, granularity)` | Query-free, class-agnostic **SAM 2** region proposals as a numbered Set-of-Mark overlay | 2 calls (3 for multi-frame tasks) |
| 🔎 `retrieve(query, knowledge_type, source_type)` | The best **SurgWiki** chunk from the selected source (`guideline`, `textbook`, `tutorial_video`, `case_record`), with provenance and a relevance score | 2 calls per source |
| ✅ `submit(answer)` | Ends the episode; the answer is checked against the task's answer contract | — |

SurgWiki search is deterministic and hybrid. BM25 and jina-embeddings-v4 dense retrieval are fused
with reciprocal rank fusion, reranked by jina-reranker-v2, and restricted to one source by a hard
filter. The paper's tool conditions are `C0` (no tools, Stage I), `C2` (perceive + retrieve,
the main Stage II setting), and `C1` / `C2R` (perceive-only / retrieve-only ablations).

## 📊 SurgKnowBench at a Glance

<table>
<tr><th>Domain</th><th>Task</th><th>Metric</th></tr>
<tr><td rowspan="3"><b>Spatial recognition</b></td><td>Tool detection</td><td>macro-F1</td></tr>
<tr><td>Triplet detection ⟨instrument, verb, target⟩</td><td>macro-F1</td></tr>
<tr><td>Tool localization</td><td>F1@0.5 (Hungarian-matched, label-constrained)</td></tr>
<tr><td rowspan="2"><b>Temporal reasoning</b></td><td>Phase recognition</td><td>accuracy</td></tr>
<tr><td>Action recognition</td><td>macro-F1</td></tr>
<tr><td rowspan="2"><b>Workflow assessment</b></td><td>Critical view of safety (CVS)</td><td>per-criterion accuracy, quadratic-weighted κ</td></tr>
<tr><td>Skill (GOALS: holistic, Calot, dissection)</td><td>MAE, quadratic-weighted κ</td></tr>
</table>

<details>
<summary><b>Datasets and sample counts (Tab. 1)</b></summary>

| Dataset | Procedure | Tasks | Samples | Hard |
|---|---|---|---:|---:|
| Cholec80 | laparoscopic cholecystectomy | phase | 42,098 | 50 |
| CholecT50 | laparoscopic cholecystectomy | tool, triplet, localization | 16,722 | 220 |
| Cholec80-CVS | laparoscopic cholecystectomy | CVS | 96 | 96 |
| HeiChole | laparoscopic cholecystectomy | action, skill | 36,137 | 86 |
| MultiBypass140 | laparoscopic Roux-en-Y gastric bypass | phase | 171,633 | 50 |
| AutoLaparo | laparoscopic hysterectomy | phase, tool | 28,491 | 100 |
| HeiCo | laparoscopic colorectal resection | phase | 4,057 | 50 |
| GraSP | robotic radical prostatectomy | phase, tool | 44,022 | 100 |
| PitVis | endoscopic pituitary surgery | phase, tool | 2,310 | 100 |
| Cataract-101 | cataract surgery | phase | 12,503 | 50 |
| CATARACTS | cataract surgery | tool | 18,533 | 50 |
| **Total** | **7 procedures** | **7 tasks** | **376,602** | **952** |

</details>

<a id="results"></a>

## 🏆 Results

### Stage I: pretrained MLLMs have limited surgical competence

<p align="center">
  <img src="docs/assets/surgknowbench_stage1_leaderboard.svg" alt="Stage I leaderboard: mean rank over 7 tasks" width="72%">
</p>

- 🔧 **Instruments are partly recognized**: the best tool-detection score is 26.1% macro-F1
  (majority baseline 13.5%), and the best localization is 22.7% F1@0.5.
- 🔗 **Relations and procedure are the frontier**: every model is below 5% macro-F1 on triplet
  detection. Even the best dataset-averaged phase accuracy stays below the majority baseline.
- 🥇 **Qwen3-VL-32B ranks first** (mean rank 3.6). Proprietary and medical-domain models show no
  consistent advantage over general-purpose open-source models.

<details>
<summary><b>Full Stage I leaderboard with 95% CIs (Tab. 2)</b></summary>

Mean rank over the seven task axes (κ for workflow axes); 95% CIs from a video-clustered
bootstrap with 1,000 resamples.

| # | Model | Group | Mean rank ↓ [95% CI] |
|---:|---|---|---|
| 1 | Qwen3-VL-32B-Instruct | open-source > 30B | **3.6** [2.7, 5.4] |
| 2 | Qwen3-VL-8B-Thinking | open-source < 10B | 6.3 [5.1, 8.6] |
| 3 | InternVL2.5-78B | open-source > 30B | 7.0 [4.7, 7.9] |
| 4 | HuatuoGPT-Vision-34B | medical | 7.6 [7.0, 9.1] |
| 5 | GPT-4o-mini | proprietary | 7.7 [6.9, 9.4] |
| 6 | Qwen3-VL-8B-Instruct | open-source < 10B | 8.1 [7.1, 9.7] |
| 7 | Qwen2.5-VL-72B-Instruct | open-source > 30B | 8.3 [6.4, 9.4] |
| 8 | Claude-Haiku-4.5 | proprietary | 8.9 [8.4, 9.9] |
| 9 | MedGemma-27B-it | medical | 9.1 [8.0, 10.7] |
| 10 | Lingshu-32B | medical | 9.2 [7.4, 10.8] |
| 11 | InternVL3-14B | open-source 10–30B | 9.7 [8.6, 11.7] |
| 12 | Gemma-3-27B-it | open-source 10–30B | 10.0 [8.0, 10.7] |
| 13 | Pixtral-12B-2409 | open-source 10–30B | 10.7 [9.4, 11.3] |
| 14 | Qwen2.5-VL-32B-Instruct | open-source > 30B | 10.9 [9.1, 12.0] |
| 15 | Qwen2.5-VL-7B-Instruct | open-source < 10B | 11.6 [11.1, 13.4] |
| 16 | InternVL2.5-8B | open-source < 10B | 11.7 [10.7, 12.6] |
| 17 | InternVL2.5-26B | open-source 10–30B | 12.6 [9.9, 12.9] |

</details>

### Stage II: tools help perception-heavy tasks, not expert judgment

<p align="center">
  <img src="docs/assets/stage2_delta_heatmap.png" alt="Change from Stage I to Stage II on SurgKnowBench-Hard" width="80%">
</p>

- 📈 **Perception-heavy tasks gain.** With full tool access, tool detection improves for 15 of 16
  backbones and action recognition for all 14 open-source backbones. In a prompt-matched
  comparison, tools add +1.4 to +9.7 macro-F1 on tool detection and +4.6 to +26.2 on action
  recognition.
- 📉 **Expert-style judgment does not.** Localization and rubric-based assessment (CVS, skill)
  change in both directions: tool access alone does not solve subjective tasks.
- 🧠 **Where agents fail.** Trajectory analysis locates the bottlenecks in formulating queries,
  integrating imperfect evidence, and grounding retrieved evidence in the final answer.

## 🎯 Takeaway

> *Generalist agents shouldn't only know **what is lacking** (knowledge gap), but also **how to
> bridge the gap** (epistemic gap).*

- **Knowledge gap.** MLLMs lack surgical knowledge, but as agents they do go looking for what is
  missing.
- **Epistemic gap.** Bridging it takes three skills that current agents have not mastered:

| Ask | Doubt | Ground |
|---|---|---|
| Query the right source, e.g. a visual case rather than a textbook "golden answer" | Withstand noisy evidence instead of letting it override correct perception | Use the evidence that was retrieved instead of ignoring it |

## ⚙️ Installation

```bash
git clone https://github.com/VITAgent/SurgAgent.git
cd SurgAgent
python -m venv .venv && source .venv/bin/activate

pip install -e '.[openai,toolbox]'                      # environment, API agents, evaluation
pip install -e '.[openai,anthropic,vllm,parallel,kb]'   # everything used for the paper runs
```

Python 3.10–3.12. The paper runs used vLLM 0.11.0, PyTorch 2.8 and Transformers 4.57 on
NVIDIA A100 80 GB GPUs. API models read `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`; see
[`.env.example`](.env.example). To check the install without data or models:

```bash
python -c "import envs, surgagent; e = surgagent.make('SurgAgentGym/SurgAgentGymEnv-v0', condition='C1', visual_config='V0'); print(sorted(e._resolved_tool_names())); e.close()"
python -m pytest -q
```

## 🚀 Quick Start

The full walkthrough is in [`docs/reproduce.md`](docs/reproduce.md).

**1 · Build SurgKnowBench** from the original datasets (we do not redistribute them):

```bash
python scripts/preprocess/preprocess_cholect50.py --source data/cholect50 --output-root data
# ...one builder per dataset in scripts/preprocess/ (see docs/reproduce.md)
python scripts/build_hard_from_ids.py --data-path data --verify   # SurgKnowBench-Hard
python tools/data_registry.py verify --root data                  # match the paper's checksums
```

**2 · Stage I**: zero-shot, full test set:

```bash
scripts/reproduce/serve_vllm.sh qwen3_vl_32b_instruct 8009 &      # the paper's vLLM settings
scripts/reproduce/run_stage1.sh qwen3_vl_32b_instruct http://127.0.0.1:8009/v1
scripts/reproduce/run_stage1.sh gpt_4o_mini                       # API models
```

**3 · Stage II**: agents in SurgAgentGym on SurgKnowBench-Hard (needs a SurgWiki index; see the
[guide](docs/reproduce.md#3-stage-ii-agentic-evaluation-on-surgknowbench-hard)):

```bash
export QDRANT_URL=http://127.0.0.1:6333
scripts/reproduce/run_stage2.sh qwen3_vl_32b_instruct C2 http://127.0.0.1:8009/v1   # perceive + retrieve
scripts/reproduce/run_stage2.sh qwen3_vl_32b_instruct C1 http://127.0.0.1:8009/v1   # perceive only
```

**4 · Scores, tables and statistics:**

```bash
scripts/reproduce/evaluate.sh stage1
scripts/reproduce/evaluate.sh stage2 no_tool c2 c1 c2r
python scripts/build_c0_breakdown_tables.py && python scripts/build_c2_hard_breakdown_tables.py
python scripts/stats/compute_per_video_scores.py && python scripts/stats/clustered_bootstrap.py
```

> [!NOTE]
> [`docs/known_issues.md`](docs/known_issues.md) lists where the paper's runs differ from this
> code's defaults: PitVis frame alignment, AutoLaparo colour channels and Stage I prompt
> revisions. It also records how closely this release was checked against the paper's logged
> requests and metric files. Please read it before comparing numbers.

## 🧩 Evaluate Your Own Model

1. Add a config under [`configs/agents/`](configs/agents/). Start from any `vllm_*.yaml` (any
   OpenAI-compatible endpoint) or from the GPT/Claude configs.
2. Serve the model and run both stages under the same protocol as the paper:

```bash
scripts/reproduce/run_stage1.sh <your_tag> http://127.0.0.1:8000/v1
scripts/reproduce/run_stage2.sh <your_tag> C2 http://127.0.0.1:8000/v1
scripts/reproduce/evaluate.sh stage1 && scripts/reproduce/evaluate.sh stage2
```

The environment enforces the answer contracts, tool schemas and budgets, so a new backbone is
scored exactly like the 17 models in the paper.

<details>
<summary><b>Models evaluated in the paper</b></summary>

| Group | Models |
|---|---|
| Proprietary | GPT-4o-mini, Claude-Haiku-4.5 |
| Open-source < 10B | InternVL2.5-8B, Qwen2.5-VL-7B-Instruct, Qwen3-VL-8B-Instruct, Qwen3-VL-8B-Thinking |
| Open-source 10–30B | Pixtral-12B-2409, InternVL3-14B, InternVL2.5-26B, Gemma-3-27B-it |
| Open-source > 30B | Qwen2.5-VL-32B-Instruct, Qwen3-VL-32B-Instruct, Qwen2.5-VL-72B-Instruct, InternVL2.5-78B |
| Medical | Lingshu-32B, MedGemma-27B-it, HuatuoGPT-Vision-34B (Stage I only) |

</details>

<a id="data-licensing"></a>

## ⚠️ Data, Licensing and Responsible Use

> [!IMPORTANT]
> This repository contains **code only**. Surgical videos, annotations and SurgWiki sources are
> **not** redistributed. Obtain each dataset from its provider under its license; App. G of the
> paper lists them with access links, and most are non-commercial.

- **Not for clinical use.** SurgKnowBench, SurgAgentGym and SurgWiki are research evaluation
  artifacts. They are not for autonomous clinical decision-making.
- **External APIs.** Runs with proprietary models send images and prompts to the respective
  providers.
- **Third-party models** keep their own licenses: SAM 2 is Apache-2.0, the jina retrieval models
  are non-commercial, and each evaluated MLLM follows its model card.

## 🗂️ Repository Structure

```text
SurgAgent/
├── benchmarks/           # SurgKnowBench loading, evaluator, metrics
├── configs/
│   ├── agents/           # the 17 evaluated models
│   ├── conditions/       # C0 / C1 / C2 / C2R tool conditions, C2-* retrieval ablations
│   ├── kb/               # SurgWiki embedding and reranker settings
│   └── visual/           # perception backend (SAM 2)
├── data/                 # task templates, label spaces, hard-set ids, checksums
├── docs/                 # reproduction guide, known issues, design notes
├── envs/surgagentgym/    # the environment and its perceive / retrieve tools
├── scripts/
│   ├── preprocess/       # dataset → SurgKnowBench builders, frame extraction
│   ├── reproduce/        # vLLM serving, Stage I / II runs, scoring
│   ├── stats/            # video-clustered bootstrap, significance tests
│   └── knowledge_base/   # SurgWiki construction
├── surgagent/            # agent adapters, answer contracts, runners, retrieval, perception
├── tests/
└── tools/                # checksum verification, repository checks
```

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@misc{zhang2026trainsurgeonbenchmarkinggeneralist,
      title={How to "train" a surgeon? Benchmarking generalist agents in surgical scene understanding}, 
      author={Gengyuan Zhang and Xiao Han and Shijie Zhou and Abdullah Koukash and Jingpei Wu and Jindong Gu and Yuqicheng Zhu and Nassir Navab and Volker Tresp},
      year={2026},
      eprint={2611.11437},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.11437}, 
}
```

## 📜 License

The code is released under [CC BY-NC 4.0](LICENSE). Datasets and third-party models remain under
their own licenses (see [above](#data-licensing)).

## 🙏 Acknowledgments

This work was sponsored by the German Federal Ministry of Research, Technology and Space (BMFTR)
under funding code 16IS26022. We thank Feng Jin for expert advice and assistance with data
curation, and Xinling Xie for assistance. Computing resources were provided by NHR@FAU (project
b306dd) and by the EuroHPC Joint Undertaking on LEONARDO at CINECA (project
EHPC-DEV-2026D02-157). We thank the creators of Cholec80, CholecT50, Cholec80-CVS, HeiChole,
MultiBypass140, AutoLaparo, HeiCo, GraSP, PitVis, Cataract-101 and CATARACTS for making their
data available.
