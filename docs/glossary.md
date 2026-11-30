# Glossary

Canonical definitions for terms used across SurgAgentGym code, docs, and discussion.
When in doubt, prefer these names over informal alternatives.

---

## Episode & Step

| Term | Definition |
|------|-----------|
| **episode** | One full interaction between an agent and an environment, from `env.reset()` to a terminal or truncated state. Produces one `EpisodeRecord`. |
| **step** | A single `env.step(action, **params)` call — typically one tool call, or one direct answer in a no-tool environment. Produces one `StepRecord`. |
| **terminated** | Episode ended because the environment reached a terminal submission state (for example, a `submit` tool call or a no-tool final answer). |
| **truncated** | Episode ended because `step_count >= max_steps` without the agent terminating. |
| **trajectory** | The ordered sequence of `StepRecord` objects within an `EpisodeRecord`. Equivalent to `episode.steps`. |
| **observation** (`obs`) | The dict returned by `reset()` and `step()`. Fields are declared in `ObservationSchema`. Always contains the five base fields plus any domain-specific extras. |
| **action** | The string name of the tool the agent wants to call (e.g., `"perceive"`, `"retrieve"`, `"submit"`). One of the two parts of an `ActionCall`. |
| **params** | The dict of keyword arguments accompanying an action (e.g., `{"query": "critical view of safety criteria", "source_type": "guideline"}`). The other part of an `ActionCall`. |
| **chat history** | The list of `{"role": ..., "content": ...}` messages held in `Chat`. Included as `obs["chat_messages"]` on every step. |

---

## Schema Classes (`surgagent/core/schema.py`)

These are the **single source of truth** — all other components consume them.

| Term | Definition |
|------|-----------|
| **`ParameterSchema`** | Typed descriptor for a single tool parameter or observation field. Carries `name`, `type`, `required`, `enum`, `default`. Validates one value and serialises to JSON Schema / text. |
| **`ToolSchema`** | Complete declaration of one tool: `name`, `description`, `parameters: list[ParameterSchema]`. Serialises to `.to_text()` (LLM prompt), `.to_json_schema()`, `.to_openai_function()`. |
| **`ActionCall`** | Structured action emitted by the agent: `action: str`, `params: dict`, `raw: str`. Created by `ActionCall.parse(raw_text)`. |
| **`ActionParseError`** | Returned by `ActionCall.parse()` when the model output cannot be parsed as a valid `{"action": ..., "params": ...}` JSON object. Triggers a retry in `BaseAgent`. |
| **`ValidationResult`** | Outcome of `ToolSchema.validate_params()` or `ObservationSchema.validate()`. Contains `ok: bool`, `errors: list[str]`, `warnings: list[str]`. Hard errors block dispatch; warnings are logged and stripped. |
| **`ObservationSchema`** | Declares the fields that must be present in every `obs` dict for a given environment. Built via `ObservationSchema.base()` or `ObservationSchema.with_extra(*fields)`. |
| **`RewardSpec`** | Descriptor capturing the *intent* of the reward signal (`type`, `range`, `terminal`, `stepwise`, `description`). Does not compute rewards — that is `OutcomeReward` / `StepwiseReward`. |
| **`StepRecord`** | Typed snapshot of one environment timestep: structured tool `action`, optional no-tool `direct_answer`, observation, reward, validation result, timing, and tool success flag. |
| **`EpisodeRecord`** | Typed summary of a complete episode: all `StepRecord`s, total reward, termination status, chat history, LLM token usage, elapsed time. |

---

## Environment & Toolbox

| Term | Definition |
|------|-----------|
| **`SurgEnv`** | Abstract Gymnasium `Env` subclass that all concrete environments inherit from. Declares `observation_schema` and `reward_spec`. Located in `surgagent/core/env.py`. |
| **`SurgAgentGymEnv`** | The concrete environment implementation in `envs/surgagentgym/env.py`. Registered as `SurgAgentGym/SurgAgentGymEnv-v0`. |
| **`Toolbox`** | Registry + dispatcher for `BaseTool` instances. Holds the tools available in an episode; exposes `schemas()` for serialisation into `obs["available_tools"]`. |
| **`BaseTool`** | Abstract base for all tools. Subclasses declare `name`, `description`, and `parameters: list[ParameterSchema]`, then implement `execute(**kwargs) -> ToolResult`. |
| **`ToolResult`** | Return value of `BaseTool.execute()`. Contains `success: bool`, `output: Any`, `error: str | None`, `terminate: bool`. Setting `terminate=True` ends the episode. |
| **`StepEngine`** | Orchestrates one step: validate params → strip undeclared extras → dispatch to tool → update chat history. Lives in `surgagent/engine/step_engine.py`. |
| **`KnowledgeBase`** (`BaseKnowledgeBase`) | Interface for the KB backend (setup / reset / query / close). Runs inside the toolbox container in remote mode; the agent process never holds a KB reference directly. |
| **local mode** | Toolbox and KB run in-process with the environment. Used in tests and quick prototyping. |
| **remote mode** | Toolbox and KB run in a Docker container; agent communicates via `RemoteToolbox` HTTP client. Used for production / reproducible evaluation. |

---

## Agent Layer

| Term | Definition |
|------|-----------|
| **`BaseAgent`** | Abstract agent with the retry loop and conversation management. Subclasses implement `_call_llm()`. Located in `surgagent/agents/base.py`. |
| **`AgentResponse`** | Return type of `agent.act()`. Holds either an `ActionCall` (`action_call`) or parsed plain text (`parsed_text`), plus usage/error metadata. |
| **`OpenAIAgent`** | Agent backed by the OpenAI (or Azure OpenAI) chat completions API. |
| **`VLLMAgent`** | Agent backed by a vLLM online serving endpoint (OpenAI-compatible API). |
| **`HFAgent`** | Agent backed by a local HuggingFace `transformers` model. Extra API kwargs are silently ignored. |
| **`LLMResponse`** | Normalised response wrapper so `StructuredOutputContract.parse()` has the same interface across all backends: `content`, `tool_calls`, `raw`. |
| **`ParsedText`** | Structured plain-text output returned by no-tool contracts such as `DirectAnswerContract`: `text` plus the original `raw` response. |
| **`StructuredOutputContract`** | Atomic unit bundling three things that must stay consistent: `system_prompt_suffix()` (how tools are described), `request_kwargs()` (API-level constraints), and `parse()` (response → `ActionCall` or `ParsedText`). Swapping the contract changes all three simultaneously. |
| **`TextJSONContract`** | Default contract. Prompts the model to emit `{"action": ..., "params": ...}` in plain text; parses with `ActionCall.parse()`. Works with any model. |
| **`DirectAnswerContract`** | No-tool contract. Prompts the model to answer directly in plain text and parses the result into `ParsedText`, not `ActionCall`. |
| **`OpenAIStructuredContract`** | Uses OpenAI `response_format` JSON schema to guarantee valid JSON. Compatible with `gpt-4o-2024-08-06`+. |
| **`VLLMGuidedContract`** | Uses vLLM `guided_json` (via `extra_body`) for token-level constrained decoding. Works with any model served by vLLM; no fine-tuning required. |
| **`ACTION_FORMAT`** | The system prompt constant that instructs the model to emit `{"action": ..., "params": ...}`. Injected by `TextJSONContract`; omitted by `OpenAIStructuredContract` and `VLLMGuidedContract` because the API enforces structure instead. |

---

## Reward

| Term | Definition |
|------|-----------|
| **`OutcomeReward`** | Terminal reward computed once when the episode ends. Compares submitted answer to ground truth using `exact`, `f1`, or `binary` matching. |
| **`StepwiseReward`** | Per-step dense reward signal (currently a stub returning `0.0`). Intended to provide training signal for RL fine-tuning before the final answer is submitted. |

---

## Benchmark & Runners

| Term | Definition |
|------|-----------|
| **`BaseBenchmark`** | Abstract base for benchmark suites. Implements `load_tasks()`, `make_env()`, `evaluate()`. |
| **`TaskInstance`** | One evaluation task wrapper with `id`, raw `data`, and optional `metadata`, plus convenience accessors such as `.goal`, `.answer`, `.media`, and `.context`. |
| **`BenchmarkConfig`** | Configuration for a benchmark run: `data_path`, `dataset`, `task_filter`, `env_id`, `env_kwargs`, `max_steps`, `splits`, `metrics`, and related metadata. |
| **`SurgKnowBench`** | Concrete benchmark for the SurgKnow-Bench surgical QA dataset. Located in `benchmarks/surgknow_bench.py`. |
| **`BatchRunner`** | Runs a benchmark over a dataset in parallel (joblib). Returns a list of `EpisodeRecord`. |
| **`ChatbotRunner`** | Interactive CLI runner for manual testing. Prompts the user for input at each step. |

---

## Multimodal Fields

| Term | Definition |
|------|-----------|
| **`media`** | Canonical multimodal observation field: an ordered list of media descriptors such as `{"kind": "image", "role": "primary", "path": "..."}` or `{"kind": "video", "role": "primary", "path": "..."}`. |
| **`media_mode`** | Cholec80 task-loading option that controls whether tasks expose `image`, `video`, or `both` in `media`. `auto` currently resolves to `image`. |
| **`context`** | Free-form dict of structured metadata accompanying the task (procedure type, difficulty, clinical notes, etc.). Rendered as text in user messages by `_obs_to_text()`. |

---

## Conventions

| Term | Canonical form | Avoid |
|------|---------------|-------|
| The core library package | `surgagent` | `surg_agent`, `SurgAgent` |
| The gym environment ID | `SurgAgentGym/SurgAgentGymEnv-v0` | any other capitalisation |
| Agent emitting a tool call | "agent calls a tool" | "agent invokes", "agent uses" |
| Episode ended by agent | "terminated" | "done", "finished" |
| Episode ended by step limit | "truncated" | "timed out", "cut off" |
| A single env–agent turn | "step" | "turn", "round", "iteration" |
| The full model input message list | "messages" | "prompt", "history" |
| System + tool description text | "system prompt" | "system message", "instruction" |
