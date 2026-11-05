# Architecture Overview

SurgAgentGym follows an OpenAI Gymnasium-style design adapted for multi-turn
LLM-agent interactions.  This document describes the component model and the
data-flow through the system.

---

## Component Map

```
┌──────────────────────────────────────────────────────────────────────┐
│                          Runner Layer                                │
│   BatchRunner (dataset evaluation)  │  ChatbotRunner (interactive)  │
└────────────────────────┬─────────────────────────────┬──────────────┘
                         │                             │
              ┌──────────▼──────────┐       ┌─────────▼─────────┐
              │       Agent         │       │      Agent         │
              │  OpenAI / vLLM / HF │       │  OpenAI / Human    │
              └──────────┬──────────┘       └─────────┬──────────┘
                         │ act(obs) → AgentResponse   │
                         │   (wraps ActionCall or ParsedText) │
                         ▼                             ▼
┌──────────────────────────────────────────────────────────────────────┐
│                        SurgEnv  (gymnasium.Env)                      │
│                                                                      │
│  reset() → (obs, info)      step(action, **params) → (obs, r, …)    │
│                                                                      │
│  ┌──────────────┐  ┌───────────────────────────┐  ┌──────────────┐  │
│  │   Toolbox    │  │       Step Engine          │  │  Knowledge   │  │
│  │              │  │  1. validate (ToolSchema)  │  │    Base      │  │
│  │  Tool A ─────┼──┤  2. strip extra params     ├──┤  (query)     │  │
│  │  Tool B      │  │  3. dispatch → execute()   │  │              │  │
│  │  Tool C      │  │  4. update Chat history    │  │              │  │
│  └──────────────┘  └───────────────────────────┘  └──────────────┘  │
│                                                                      │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  Reward Module                                               │    │
│  │  OutcomeReward (terminal)    StepwiseReward (per-step)       │    │
│  └─────────────────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────────────────┘
                         │
              ┌──────────▼──────────┐
              │     Benchmark       │
              │  load_tasks()       │
              │  evaluate()         │
              │  make_env()         │
              └─────────────────────┘
```

---

## Package Layout

```
SurgAgentGym/
├── surgagent/                   # Core library
│   ├── core/
│   │   ├── schema.py            # ParameterSchema, ToolSchema, ActionCall, ValidationResult,
│   │   │                        # ObservationSchema, StepRecord, EpisodeRecord, RewardSpec
│   │   ├── env.py               # SurgEnv base class (observation_schema, reward_spec attrs)
│   │   ├── spaces.py            # Custom Gymnasium spaces
│   │   └── registry.py         # make() / register() / spec()
│   ├── toolbox/
│   │   ├── base.py              # BaseTool (uses ParameterSchema), ToolResult
│   │   └── toolbox.py           # Toolbox — register / dispatch / schemas()
│   ├── knowledge_base/
│   │   └── base.py              # BaseKnowledgeBase
│   ├── engine/
│   │   └── step_engine.py       # StepEngine — validate → strip → dispatch → chat
│   ├── reward/
│   │   ├── base.py              # BaseReward
│   │   ├── outcome.py           # OutcomeReward (exact / F1 / binary)
│   │   └── stepwise.py          # StepwiseReward
│   ├── agents/
│   │   ├── base.py              # BaseAgent + AgentResponse (wraps ActionCall or parsed text)
│   │   ├── openai_agent.py      # OpenAI / Azure agent
│   │   ├── vllm_agent.py        # vLLM serving agent
│   │   └── hf_agent.py          # HuggingFace local agent
│   ├── runners/
│   │   ├── batch.py             # BatchRunner
│   │   └── chatbot.py           # ChatbotRunner
│   ├── benchmark/
│   │   └── base.py              # BaseBenchmark, TaskInstance, BenchmarkConfig
│   └── utils/
│       ├── chat.py              # Chat + Message
│       └── logging.py           # get_logger()
│
├── envs/                        # Concrete environment implementations
│   └── surgagentgym/
│       └── env.py               # SurgAgentGymEnv
│
├── benchmarks/                  # Concrete benchmark implementations
│   └── surgknow_bench.py        # SurgKnowBench
│
├── scripts/
│   ├── run_batch.py             # CLI: batch evaluation
│   └── run_chatbot.py           # CLI: interactive chatbot
│
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── requirements-docker.txt
│
├── tests/
│   ├── test_env.py
│   ├── test_agent.py
│   ├── test_benchmark.py
│   └── test_schema.py           # schema unit + integration tests
│
├── docs/
│   ├── architecture.md          # ← this file
│   ├── environments.md
│   ├── agents.md
│   └── benchmarks.md
│
└── pyproject.toml
```

---

## Orchestration Schema (`surgagent/core/schema.py`)

The schema module is the **single source of truth** for tool declarations,
action parsing, parameter validation, and environment-level contracts.
Everything else in the stack consumes it rather than defining its own format.

```
ParameterSchema          ← one typed parameter on a tool or observation field
    └─ name, type, required, default, enum
    └─ validate(value) → list[str]          (per-value type check)
    └─ to_json_schema() / to_text() / to_dict()

ToolSchema               ← complete tool declaration
    └─ name, description, parameters: list[ParameterSchema]
    └─ validate_params(dict) → ValidationResult
    └─ to_text()             → plain text for LLM system prompt
    └─ to_json_schema()      → JSON Schema object
    └─ to_openai_function()  → OpenAI function-calling dict
    └─ to_dict() / from_dict()

ValidationResult         ← outcome of validate_params() / ObservationSchema.validate()
    └─ ok: bool, errors: list[str], warnings: list[str]

ActionCall               ← structured action emitted by the agent
    └─ action: str, params: dict, raw: str
    └─ ActionCall.parse(raw) → ActionCall | ActionParseError
    └─ to_dict() / to_json()

ParsedText               ← structured plain-text answer emitted in no-tool mode
    └─ text: str, raw: str

ObservationSchema        ← declares fields always present in every SurgEnv obs
    └─ fields: list[ParameterSchema]
    └─ ObservationSchema.base()              → five standard fields
    └─ ObservationSchema.with_extra(*fields) → base + domain-specific fields
    └─ validate(obs: dict) → ValidationResult
    └─ field_names() → list[str]

RewardSpec               ← template descriptor for the reward signal (design TBD)
    └─ type: "binary"|"continuous"|"sparse"|"dense"|"shaped"|"unknown"
    └─ range: tuple[float, float], terminal: bool, stepwise: bool
    └─ description: str   (free-text design note)

StepRecord               ← typed payload for one environment timestep
    └─ step: int, action: ActionCall|None, direct_answer: str|None, observation: dict
    └─ reward: float, terminated: bool, truncated: bool
    └─ tool_success: bool, validation: ValidationResult, elapsed: float
    └─ done: bool  (property)
    └─ to_dict()

EpisodeRecord            ← typed payload for a complete episode (returned by BatchRunner)
    └─ task_id, idx, steps: list[StepRecord], total_reward, terminated, truncated
    └─ chat: list[dict], usage: dict, elapsed: float, metadata: dict
    └─ success: bool  (property)
    └─ n_steps: int   (property)
    └─ to_dict()
    └─ __getitem__ / get / __contains__  (backward-compat dict-style access)
       "reward" → total_reward  |  "steps" → n_steps  |  "trajectory" → step dicts
```

---

## Episode Data Flow

```
reset(seed, options)
    │
    ├─ Instantiate / select task
    ├─ Clear Chat history
    ├─ _get_initial_observation()
    └─ Return (obs, info)
         │
         │  obs["available_tools"] = list of ToolSchema.to_dict()
         │                           (round-trips via ToolSchema.from_dict())
         ▼
    agent.act(obs)
         │
         ├─ First call: _build_system_prompt(list[ToolSchema])
         │       uses ToolSchema.to_text() for each tool
         │
         ├─ _call_llm(messages) → LLMResponse
         │
         ├─ contract.parse(LLMResponse) → ActionCall | ParsedText | ActionParseError
         │       retry up to n_retries on parse failure
         │
         └─ Return AgentResponse(action_call=... or parsed_text=..., usage=…)
                │
                │  tool mode: response.action / .params come from ActionCall
                │  no-tool mode: response.parsed_text → response.env_action
                ▼
step(action, **params)
    │
    └─ StepEngine.execute(action, params, chat)
            │
            ├─ 1. Unknown tool? → ToolResult(success=False)
            │
            ├─ 2. ToolSchema.validate_params(params)
            │       → ValidationResult(errors, warnings)
            │       hard errors → ToolResult(success=False), no dispatch
            │       warnings    → log, strip extra params, proceed
            │
            ├─ 3. toolbox.dispatch(action, **clean_params)
            │       → tool.execute(**clean_params) → ToolResult
            │
            ├─ 4. chat.add_message(...)
            │
            ├─ terminated = tool_result.terminate
            ├─ truncated  = step_count >= max_steps
            │
            ├─ reward = compute_outcome_reward(info)   if done
            │         = compute_step_reward(obs, info) otherwise
            │
            │  info["validation"]         = ValidationResult
            │  info["validation_errors"]  = list[str]
            │  info["validation_warnings"]= list[str]
            │
            └─ Return (obs, reward, terminated, truncated, info)
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Central schema module** | Tool declaration, LLM prompt format, param validation, and environment contracts are defined once and consumed everywhere — no format duplication |
| `StructuredOutputContract.parse()` owns parsing in the agent layer | Keeps prompt format, API constraints, parsing, and retry repair logic aligned; `ActionCall.parse()` remains the default parser for text-JSON tool calls |
| Validation before dispatch | The engine catches type errors and missing params before any tool code runs; the agent gets a clear error message to self-correct |
| Extra params → warning, not error | Permissive by default so LLMs that over-specify don't break; `strict=True` available for environments that need it |
| One action per `step()` | Preserves Gymnasium API compatibility; outer runners implement multi-turn loops |
| Chat history in observation | Gives the LLM full context without the environment managing truncation |
| Toolbox as registry | Environments can expose different tool subsets; tools are swappable without changing the env class |
| `ObservationSchema` on `SurgEnv` | Documents the contract between env and agent; validates that `_augment_obs` always emits the expected fields |
| `RewardSpec` as template | Captures reward intent during early design without enforcing anything; swap for a real spec once the reward design is finalised |
| `EpisodeRecord` / `StepRecord` | Typed result objects replace raw dicts; backward-compat dict access (`record["reward"]`) preserves existing benchmark code |
| Outcome + step-wise rewards separate | Decouples the primary evaluation metric from the training signal |
| Containerised toolbox / KB | Ensures reproducibility across machines regardless of local dependencies |
