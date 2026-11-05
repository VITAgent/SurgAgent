# Configuration System Design

Design document for the three-axis configuration system.
**Status: Partially implemented.**

Current implementation in this repo includes condition/visual profile files:
- `configs/conditions/*.yaml`
- `configs/visual/*.yaml`

`scripts/run_batch.py` passes `condition` and `visual_config` to the env.
The env resolves matching YAML profiles by default.
`SurgAgentGymEnv` also materializes a minimal runtime `EnvConfig` dataclass
(`ToolboxConfig`, `KBConfig`, `RewardConfig`) from those profiles.

---

## Core idea

A complete experiment run is fully determined by three independent config objects:

```
BenchmarkConfig  ×  EnvConfig  ×  AgentConfig
  (what tasks)      (what env)    (what agent)
```

Each axis can change independently. Results are only comparable when all three
are identical between runs.

---

## Ownership boundary

| Concern | Owner |
|---------|-------|
| Dataset, task distribution, dataset version, eval metrics | `BenchmarkConfig` |
| Tools, KB, interaction rules, observation structure, reward function | `EnvConfig` |
| Model, generation params, prompt version, structured output contract | `AgentConfig` |

Two explicit decisions baked in:
- **Task definition is the benchmark's responsibility** — the env does not know
  what dataset it is being evaluated on.
- **Reward function is fixed in the env** — the benchmark cannot swap it.

---

## EnvConfig

Covers everything that affects how the environment behaves, independent of tasks.

```
EnvConfig
├── ToolboxConfig
│   ├── tools: list[str]          # registered tool names, e.g. ["lookup", "submit"]
│   └── versions: dict[str, str]  # tool_name → version, e.g. {"lookup": "1.0"}
│
├── KBConfig  (ABC)
│   ├── InMemoryKBConfig(dataset_version: str)
│   ├── ChromaDBConfig(dataset: str, dataset_version: str, ...)
│   └── BM25Config(index_path: str, dataset_version: str, ...)
│
├── InteractionConfig
│   ├── max_steps: int
│   └── strict_validation: bool   # hard-fail on undeclared params
│
├── ObsConfig
│   ├── include_video: bool
│   ├── include_context: bool
│   └── chat_truncation: int | None   # max messages kept; None = no truncation
│
└── RewardConfig
    ├── outcome: "exact" | "f1" | "binary"
    ├── stepwise_enabled: bool
    └── stepwise_weights: dict        # e.g. {"relevant_lookup": 0.1, "step_penalty": -0.02}
```

---

## AgentConfig

Covers everything that affects how the agent behaves, independent of the environment.

```
AgentConfig
├── model: str              # e.g. "gpt-4o-2024-08-06", "meta-llama/Meta-Llama-3-8B"
├── provider: str           # "openai" | "vllm" | "hf"
├── temperature: float
├── max_tokens: int
├── max_frames: int         # prompt-time cap for multi-frame visual inputs
├── n_retries: int
├── contract: str           # "text_json" | "openai_structured" | "vllm_guided"
└── prompt_version: str     # human-readable label, e.g. "v1.0", "v1.1-cot"
                            # actual prompt content is in code and tracked by git
```

---

## BenchmarkConfig

Covers task selection, evaluation, and the env to run against.

```
BenchmarkConfig
├── env_id: str              # "SurgAgentGym/SurgAgentGymEnv-v0"  ← interface contract
├── env_config: EnvConfig    # tools, KB, rules, reward           ← runtime configuration
├── dataset: str             # dataset name or path
├── dataset_version: str
├── split: str               # "train" | "val" | "test"
├── task_filter: dict        # e.g. {"difficulty": "hard", "procedure": "cholecystectomy"}
├── max_tasks: int | None    # cap for quick runs; None = full split
└── metrics: list[str]       # e.g. ["accuracy", "mean_steps", "mean_reward"]
```

`env_id` and `env_config` are both required and serve different roles:
- **`env_id`** pins the observation schema and interaction logic — changing it may
  break agent code (bump only on interface breaking changes).
- **`env_config`** controls what the env is initialised with — tools, KB backend,
  reward weights, etc. — without touching the interface.

`make()` accepts both:

```python
surgagent.make(env_id, config=env_config)
```

---

## Runner as the assembly point

`BatchRunner` and `ChatbotRunner` are the natural place to receive all three configs,
construct the env and agent, and run the loop.

```
BatchRunner(
    benchmark_config=...,   # includes env_id + env_config
    agent_config=...,
)
→ list[EpisodeRecord]
```

`ChatbotRunner` follows the same pattern for interactive sessions.

---

## Traceability: config snapshots in EpisodeRecord

Every `EpisodeRecord` stores a snapshot of all three configs used to produce it.
No external lookup needed to understand a result file.

```
EpisodeRecord
├── ...existing fields...
├── benchmark_config: dict   # snapshot
├── env_config: dict         # snapshot
└── agent_config: dict       # snapshot
```

This makes cross-run comparison straightforward: diff the three config snapshots
to see exactly what changed between two results.

---

## Coupling between configs

The three axes are largely orthogonal. The only meaningful coupling:

| Coupling | Where | How to handle |
|---------|-------|--------------|
| `contract` ↔ `provider` | within `AgentConfig` | validate internally: `openai_structured` requires `openai`; `vllm_guided` requires `vllm` |
| `ObsConfig.include_video` ↔ agent multimodal capability | across `EnvConfig` / `AgentConfig` | let runtime error surface naturally; no config-layer enforcement needed |

All other apparent couplings are not real constraints:
- Tool descriptions in the system prompt are generated dynamically from `ToolSchema.to_text()` at runtime, so `prompt_version` does not need to track tool changes.
- KB content and task dataset can be updated independently.

---

## Profile system (future)

A profile is a named, registered config instance — profiling is config plus a name.

```python
# config (anonymous)
EnvConfig(toolbox=ToolboxConfig(tools=["lookup", "submit"]), ...)

# profile (named, reusable)
register_env_profile("base", EnvConfig(...))
env = surgagent.make("SurgAgentGym/SurgAgentGymEnv-v0", profile="base")
```

Profile registry is an optional convenience layer on top of config dataclasses.
Add it when the number of named variants justifies it — not needed yet.

---

## Env ID versioning vs config versioning

These are separate concerns and must not be conflated:

| Version type | Meaning | When to bump |
|-------------|---------|--------------|
| Env ID version (`v0`, `v1`) | Observation schema or action space interface changed — old agent code may break | Only on breaking interface changes |
| `ToolboxConfig.versions` | Tool behaviour changed, interface compatible | On any tool update |
| `KBConfig.dataset_version` | KB content updated | On any KB data update |
| `AgentConfig.prompt_version` | System prompt wording changed | On any prompt edit |
