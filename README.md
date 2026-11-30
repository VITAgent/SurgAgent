# SurgAgentGym

An OpenAI Gymnasium-style agentic environment framework for surgical AI research.
SurgAgentGym standardises how LLM-based agents interact with surgical tools,
knowledge bases, and evaluation datasets — enabling reproducible benchmarking
and rapid environment development.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                       BENCHMARK  (SurgKnow-Bench)                   │
│       Constructs tasks · Drives batch runs · Outputs metrics        │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                    ENVIRONMENT  (SurgAgentGym)                      │
│   Accepts (Q, video, context) · Runs episode step loop              │
│   Returns (answer, trajectory, reward)                              │
│                                                                     │
│   ┌─────────────────────────────────────────────────────────────┐   │
│   │              Toolbox Container  (Docker :8080)              │   │
│   │   FastAPI server · LookupTool · SubmitTool · SurgKnowKB     │   │
│   └─────────────────────────────────────────────────────────────┘   │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                    AGENT  (pluggable)                               │
│   Receives Observation · Returns Action (tool_call | text_response) │
│   No KB or trajectory awareness                                     │
└─────────────────────────────────────────────────────────────────────┘
```

**Key principle:** The Benchmark is one consumer of the Environment — not the only one.
The same environment also supports CLI interactive mode and (planned) Web UI streaming.
All three modes share the same episode step loop.

---

## Features

- **Gymnasium-compatible** — drop-in with Gymnasium wrappers, vectorisation, and tooling
- **Multi-turn tool calling** — environments expose a typed toolbox; agents call tools over multiple turns
- **Single-turn zero-shot baseline** — `SurgAgentGymNoToolEnv` reuses the same tasks without any tool calls
- **Containerised toolbox + KB** — tools and knowledge base run in Docker, isolated from the agent process; the main process uses `RemoteToolbox` over HTTP
- **Pluggable knowledge bases** — `SurgKnowKB` ships as a library component; swap in ChromaDB, BM25, or dense retrieval
- **Three agent backends** — OpenAI API, vLLM online serving, HuggingFace local models
- **Three interaction modes** — batch evaluation, interactive CLI chatbot, (planned) Web UI
- **Typed result records** — `EpisodeRecord` / `StepRecord` replace raw dicts; backward-compat dict access preserved
- **Central orchestration schema** — `ToolSchema`, `ObservationSchema`, `RewardSpec`, `ActionCall` are the single source of truth across all layers
- **Benchmark framework** — `SurgKnowBench` bundles dataset, env config, and metrics together

---

## Installation

```bash
git clone https://github.com/your-org/SurgAgentGym.git
cd SurgAgentGym

# Core only (no LLM backend)
pip install -e .

# With OpenAI agent support
pip install -e ".[openai]"

# With toolbox HTTP client (RemoteToolbox)
pip install -e ".[toolbox]"

# With HuggingFace + 4-bit quantisation
pip install -e ".[hf-quant]"

# Development
pip install -e ".[dev]"

# OR
uv .venv
source .venv/bin/activate
uv pip install vllm==0.11.0 --torch-backend=cu128
uv pip install -e ".[hf-quant,vllm,parallel,dev]"
```

**Python ≥ 3.10 required.**

---

## Quick Start

### Local mode (in-process toolbox)

```python
import envs          # registers built-in environments
import surgagent

env = surgagent.make("SurgAgentGym/SurgAgentGymEnv-v0")
obs, info = env.reset(options={"task": {
    "id": "t0",
    "goal": "What is pneumoperitoneum?",
    "answer": "CO2",
}})

print(obs["goal"])            # "What is pneumoperitoneum?"
print(obs["available_tools"]) # [{"name": "lookup", ...}, {"name": "submit", ...}]

obs, reward, terminated, truncated, info = env.step("lookup", keyword="pneumoperitoneum")
print(obs["output"])   # "Pneumoperitoneum is the insufflation of CO2 gas…"

obs, reward, terminated, truncated, info = env.step("submit", answer="CO2")
print(reward)          # 1.0
print(terminated)      # True
```

### Containerised mode (toolbox + KB in Docker)

```bash
# Start the toolbox container (exposes tools + KB on :8080)
docker compose -f docker/docker-compose.yml up --build
```

```python
import envs
import surgagent

# RemoteToolbox proxies all tool calls to the container over HTTP
env = surgagent.make(
    "SurgAgentGym/SurgAgentGymEnv-v0",
    toolbox_url="http://localhost:8080",
)
obs, info = env.reset()
# Same API — the env doesn't know or care whether tools are local or remote
```

### Zero-shot baseline (no tools)

```python
import envs
import surgagent
from surgagent.agents import OpenAIAgent

env = surgagent.make("SurgAgentGym/SurgAgentGymNoToolEnv-v0")
agent = OpenAIAgent(config={
    "model": "gpt-4o",
    "temperature": 0.0,
    "no_tool": True,
})

obs, info = env.reset(options={"task": {
    "id": "t0",
    "goal": "What gas is used for pneumoperitoneum?",
    "answer": "CO2",
}})

response = agent.act(obs)
obs, reward, terminated, truncated, info = env.step(response.env_action)
print(response.parsed_text)  # "CO2"
print(reward)           # 1.0
```

### Run a benchmark

```python
import envs
from benchmarks.surgknow_bench import SurgKnowBench
from surgagent.agents import OpenAIAgent
from surgagent.runners.batch import BatchRunner

benchmark = SurgKnowBench()
env = benchmark.make_env()
agent = OpenAIAgent(config={"model": "gpt-4o", "temperature": 0.0})

runner = BatchRunner(env=env, agent=agent)
results = runner.run(tasks=benchmark.load_tasks(split="test"),
                     output_path="results/run1.jsonl")

print(benchmark.evaluate(results))
# {
#   'overall': {'total_tasks': 4, ...},
#   'gpt-4o': {
#     'datasets': {
#       'cholect50': {
#         'tasks': {
#           'tool_detection': {
#             'task_level': 'L1',
#             'n': 4,
#             'metrics': {
#               'accuracy': 0.75,
#               'precision': 0.8,
#               'recall': 0.75,
#               'f1': 0.7742,
#               'macro_f1': 0.72,
#               'jaccard': 0.6316,
#             },
#           },
#         },
#       },
#     },
#   },
# }
```

### CLI

```bash
# Batch evaluation with the perceive-only condition
python scripts/run_batch.py \
    --benchmark SurgKnowBench \
    --agent openai --model gpt-4o \
    --condition C1 --visual-config V1 \
    --split test --output results/run1.jsonl

# Condition / visual profiles are loaded from:
# - configs/conditions/<condition>.yaml
# - configs/visual/<visual-config>.yaml
# Conditions:
#   C0      no tools (single-step direct answer; alias of --no-tool)
#   C1      perceive tool only
#   C2-C4   perceive + lookup with pilot / extended / case-level KB
#   C-Full  perceive + lookup with the full KB
# Runtime switching uses names only, e.g.
#   env.configure(condition="C1", visual_config="V1")

# Zero-shot baseline on the no-tool environment (equivalent to --condition C0)
python scripts/run_batch.py \
    --benchmark SurgKnowBench \
    --agent openai --model gpt-4o \
    --no-tool \
    --split test --output results/zeroshot.jsonl

# Interactive chatbot (human drives)
python scripts/run_chatbot.py --env SurgAgentGym/SurgAgentGymEnv-v0

# Interactive chatbot (agent drives)
python scripts/run_chatbot.py \
    --env SurgAgentGym/SurgAgentGymEnv-v0 \
    --agent openai --model gpt-4o

# Interactive zero-shot baseline
python scripts/run_chatbot.py \
    --agent openai --model gpt-4o \
    --no-tool
```

### Evaluate Saved vLLM Rollouts (no sbatch required)

If you already have rollout JSONLs under `results/v0`, you can evaluate them
directly on the login node. Example for Pixtral:

```bash
source /home/stud/szhou/miniconda3/etc/profile.d/conda.sh
conda activate surgbench

MODEL_TAG=pixtral_12b_2409 \
NO_TOOL=1 \
DATASETS="cholec80-CVS cholect50 heichole cataract-101" \
SPLIT=test \
bash scripts/run_slurm/eval_vllm_model.sh
```

This writes evaluation JSON/CSV files under `eval_results/v0/no_tool/`.

---

## Project Structure

```
SurgAgentGym/
├── surgagent/                  # Core library
│   ├── core/                   # SurgEnv, schema, registry, spaces
│   │   └── schema.py           # ToolSchema, ObservationSchema, RewardSpec,
│   │                           # ActionCall, StepRecord, EpisodeRecord
│   ├── toolbox/                # BaseTool, Toolbox, RemoteToolbox, server
│   ├── knowledge_base/         # BaseKnowledgeBase, SurgKnowKB
│   ├── engine/                 # StepEngine (validate → dispatch → chat)
│   ├── reward/                 # OutcomeReward, StepwiseReward
│   ├── agents/                 # OpenAI / vLLM / HF agents
│   ├── runners/                # BatchRunner, ChatbotRunner
│   ├── benchmark/              # BaseBenchmark, TaskInstance, BenchmarkConfig
│   └── utils/                  # Chat history, logging
│
├── envs/
│   └── surgagentgym/           # SurgAgentGymEnv  (local + remote mode)
│
├── benchmarks/
│   └── surgknow_bench.py       # SurgKnowBench
│
├── docker/
│   ├── Dockerfile              # Toolbox container image
│   ├── docker-compose.yml      # Toolbox + optional ChromaDB / Postgres
│   ├── requirements-docker.txt # Container Python deps (FastAPI, uvicorn, …)
│   └── toolbox/
│       └── entrypoint.py       # Registers tools + KB, starts uvicorn
│
├── scripts/                    # run_batch.py, run_chatbot.py
├── tests/                      # 100 pytest tests
└── docs/                       # architecture.md, environments.md, agents.md, benchmarks.md
```

---

## Toolbox Container

The toolbox and knowledge base run inside Docker, fully isolated from the agent process.

```
Agent process                     Docker container (:8080)
─────────────────────             ──────────────────────────────────
SurgAgentGymEnv                   entrypoint.py
  toolbox = RemoteToolbox   ──▶   FastAPI  GET /health
                                           GET /tools   → list[ToolSchema]
  env.step("lookup", ...)   ──▶   POST /execute
                                     LookupTool → SurgKnowKB.query()
                                           → ToolResult
```

```bash
# Start
docker compose -f docker/docker-compose.yml up --build

# Custom data directory
SURGAGENT_DATA_DIR=/path/to/data docker compose -f docker/docker-compose.yml up

# Check health
curl http://localhost:8080/health
# {"status": "ok", "tools": ["lookup", "submit"]}

# List tools
curl http://localhost:8080/tools

# Call a tool directly
curl -X POST http://localhost:8080/execute \
     -H "Content-Type: application/json" \
     -d '{"action": "lookup", "params": {"keyword": "cholecystectomy"}}'
```

---

## Agent Backends

| Backend | Install | Notes |
|---------|---------|-------|
| OpenAI API | `pip install -e ".[openai]"` | GPT-4o, Azure OpenAI, any OpenAI-compatible endpoint |
| vLLM | `pip install -e ".[openai]"` | Point `base_url` at your vLLM server |
| HuggingFace | `pip install -e ".[hf-quant]"` | Local inference, 4-bit quantisation |

See [docs/agents.md](docs/agents.md) for configuration details.

---

## Schema System

All layers share a single schema module (`surgagent/core/schema.py`):

| Class | Purpose |
|-------|---------|
| `ParameterSchema` | Typed parameter declaration for tools and observation fields |
| `ToolSchema` | Full tool declaration — serialises to plain text, JSON Schema, or OpenAI function-calling format |
| `ActionCall` | Structured agent action parsed from raw LLM output |
| `ValidationResult` | Outcome of parameter validation (errors + warnings) |
| `ObservationSchema` | Declares fields always present in every observation dict |
| `RewardSpec` | Design-time descriptor for the reward signal |
| `StepRecord` | Typed payload for one environment timestep |
| `EpisodeRecord` | Typed payload for a complete episode (returned by `BatchRunner`) |

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest
```

---

## Documentation

| File | Contents |
|------|----------|
| [docs/architecture.md](docs/architecture.md) | Component diagram, data-flow, design decisions |
| [docs/environments.md](docs/environments.md) | Creating environments, tools, KBs, reward modules, containerised toolbox |
| [docs/agents.md](docs/agents.md) | Agent backends, configuration, custom agents |
| [docs/benchmarks.md](docs/benchmarks.md) | Benchmark API, JSONL format, parallel evaluation, result format |
| [data/README.md](data/README.md) | Preprocessed ``data/`` layout, JSONL schema, ``expand_interval_media``, datasets |
| [ROADMAP.md](ROADMAP.md) | Outstanding work and planned features |

---

## References

- [Farama Gymnasium](https://github.com/Farama-Foundation/Gymnasium) — environment API and design patterns
- [MedAgentGym](https://github.com/wshi83/MedAgentGym) — LLM-agent gym for medical EHR tasks

---

## License

MIT License. See `LICENSE` for details.
