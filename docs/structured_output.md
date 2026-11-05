# Structured Output

How SurgAgentGym controls the format of model responses across different backends.

---

## Core concept

When an agent calls a tool, three things must agree with each other:

1. **How tools are described in the system prompt** — the model needs to know what tools exist and what they do
2. **How the API call is constrained** — whether via a `response_format` schema, token-level guided decoding, or nothing at all
3. **How the response is parsed back** — different APIs return structured data in different fields

These three cannot be mixed independently. A JSON-text prompt paired with a function-calling parser, or a guided-decoding request with no prompt description, will both fail silently. `StructuredOutputContract` bundles all three into one object that is swapped atomically.

---

## Architecture

```
BaseAgent.act()
│
├── _build_system_prompt(tools)
│       └── contract.system_prompt_suffix(tools)   ← prompt side
│
├── _call_llm(messages, **contract.request_kwargs(tools))  ← API side
│       └── returns LLMResponse
│
└── contract.parse(LLMResponse)                    ← parsing side
        └── returns AgentStep | ParsedText | ActionParseError
```

`LLMResponse` is a thin normalisation wrapper so `parse()` always receives the same interface regardless of backend:

```python
@dataclass
class LLMResponse:
    content: str | None      # message.content (text / JSON string)
    tool_calls: list | None  # message.tool_calls (native function calling)
    raw: Any                 # original response object for debugging
```

---

## Contracts

For the current OpenAI **smoke version**, the recommended path is:

1. `OpenAIAgent`
2. default `TextJSONContract`
3. `/responses` as the preferred OpenAI carrier, with `chat.completions` fallback
4. minimal action schema compatible with the current environment:
   `lookup` for tool use, `submit` for final answer

This keeps the first M2 baseline simple. `OpenAIStructuredContract` remains
available when a model/API combination supports `response_format`, but it is
not required for the initial smoke path.

### When to use which contract

- Use `TextJSONContract` for the default smoke baseline and the widest backend compatibility.
- Use `OpenAIStructuredContract` only when you are explicitly running on an OpenAI-compatible API that supports `response_format` and you want the API to enforce valid JSON output.
- `OpenAIStructuredContract` is optional and is not the default contract for the initial smoke path.

### `TextJSONContract` (default)

Works with any model that follows text instructions. No API-level constraints.

| | |
|---|---|
| **system_prompt_suffix** | JSON format instruction (`ACTION_FORMAT`) + tool descriptions via `ToolSchema.to_text()` |
| **request_kwargs** | `{}` — plain text contract; `OpenAIAgent` chooses `/responses` or `chat.completions` |
| **parse** | extracts optional `Reasoning: ...` + `ActionCall.parse(response.content)` |

`reasoning_mode` controls whether the contract asks for and parses the optional
`Reasoning: ...` line. When `reasoning_mode="off"`, the contract requests only
the JSON action and returns `AgentStep(reasoning=None, action_call=...)`.

System prompt suffix example:
```
Optionally start with one short line in this format:
  Reasoning: <brief rationale for the next action>
Then respond with ONLY one JSON object in this exact format:
  {"action": "<tool_name>", "params": {<key>: <value>, ...}}
Do not include any text after the JSON object.

Available tools:
[lookup] Look up a surgical concept in the knowledge base.
    keyword (string, required): Keyword or phrase to search for.
[submit] Submit your final answer to the question.
    answer (string, required): Your final answer.
```

---

### `DirectAnswerContract`

Used for no-tool, single-turn baselines where the model should answer the task
directly instead of emitting a tool call.

| | |
|---|---|
| **system_prompt_suffix** | Direct-answer instruction only; no tool descriptions |
| **request_kwargs** | `{}` — plain chat completions call |
| **parse** | Returns `ParsedText(text=...)`; parses `{"answer": ...}` by default, uses `{"reasoning": ..., "answer": ...}` when reasoning is on, and switches `tool_localization` to a list-of-boxes JSON answer |

System prompt suffix example:
```
{"answer": "<direct answer>"}
```

With `reasoning_mode="on"`, the contract instead requests:
```
{"reasoning": "<brief rationale>", "answer": "<direct answer>"}
```

For `tool_localization`, the contract instead expects a structured box list:
```
{"answer": [{"instrument": "grasper", "x1": 0.51, "y1": 0.18, "w": 0.22, "h": 0.12}]}
```

For `triplet_detection`, the contract expects a structured triplet list:
```
{"answer": [{"instrument": "grasper", "verb": "grasp", "target": "gallbladder"}]}
```

For collection-style no-tool tasks such as `tool_detection`, `action_recognition`,
and `triplet_detection`, an empty answer is valid when the task prompt says
"if none, output empty". In the shared prompt-only `DirectAnswerContract`, the
empty collection should still use the task-shaped JSON form:
```
{"answer": []}
```

Backend-native no-tool contracts for OpenAI / vLLM may additionally allow an
empty string alternative in their response schema for compatibility with older
outputs, but the recommended format remains the task-shaped JSON collection.

---

### `OpenAIStructuredContract`

Uses the OpenAI [structured outputs](https://platform.openai.com/docs/guides/structured-outputs) API (`response_format` with `json_schema`). The API guarantees the model emits valid JSON matching the step schema — no format instruction needed in the prompt.

Compatible with: `gpt-4o-2024-08-06` and later, o-series models, and any OpenAI-compatible endpoint that supports `response_format`.

| | |
|---|---|
| **system_prompt_suffix** | Tool descriptions only — no JSON format instruction |
| **request_kwargs** | `response_format={"type": "json_schema", "json_schema": {"name": "agent_step", "schema": <schema>, "strict": false}}` |
| **parse** | Extract nested `action_call`, parse it with `ActionCall.parse(...)`, and wrap it into `AgentStep(reasoning=<optional reasoning>, action_call=...)` |

Step schema sent to the API:
```json
{
  "type": "object",
  "properties": {
    "reasoning": {"type": "string"},
    "action_call": {
      "type": "object",
      "properties": {
        "action": {"type": "string", "enum": ["lookup", "submit"]},
        "params": {"type": "object"}
      },
      "required": ["action", "params"]
    }
  },
  "required": ["action_call"]
}
```

> **Note on strict mode:** `strict: false` is used because `params` is a free-form object whose properties depend on which tool is called. OpenAI strict mode requires `additionalProperties: false` on all nested objects, which would block dynamic parameters. The nested `action` field is still constrained to an enum of registered tool names. Per-parameter validation is handled downstream by `StepEngine`.

When `reasoning_mode="off"`, the outer step schema omits the `reasoning`
field and only requires `action_call`.

---

### `VLLMGuidedContract`

Uses vLLM's [guided decoding](https://docs.vllm.ai/en/v0.8.2/features/structured_outputs.html) (`guided_json` via `extra_body`) to enforce the output schema at the token level. Works with any model served by vLLM — no fine-tuning for tool calling required.

Compatible with: vLLM ≥ 0.4.0 (online serving, OpenAI-compatible API).

`VLLMAgent` uses this contract by default unless you pass a different contract
explicitly.

| | |
|---|---|
| **system_prompt_suffix** | Tool descriptions only — no JSON format instruction |
| **request_kwargs** | `extra_body={"guided_json": <schema>}` (optionally + `guided_decoding_backend`) |
| **parse** | Extract nested `action_call`, parse it with `ActionCall.parse(...)`, and wrap it into `AgentStep(reasoning=<optional reasoning>, action_call=...)` |

```python
# Default backend (server decides)
VLLMGuidedContract()

# Explicit backend
VLLMGuidedContract(backend="xgrammar")   # or "outlines", "lm-format-enforcer"
```

Step schema:
```json
{
  "type": "object",
  "properties": {
    "reasoning": {"type": "string"},
    "action_call": {
      "type": "object",
      "properties": {
        "action": {"type": "string", "enum": ["lookup", "submit"]},
        "params": {"type": "object"}
      },
      "required": ["action", "params"],
      "additionalProperties": false
    }
  },
  "required": ["action_call"],
  "additionalProperties": false
}
```

When `reasoning_mode="off"`, the outer step schema omits the `reasoning`
field and only requires `action_call`.

---

## Comparison

| | `TextJSONContract` | `DirectAnswerContract` | `OpenAIStructuredContract` | `VLLMGuidedContract` |
|---|---|---|---|---|
| **Mode** | Tool-calling | No-tool direct answer | Tool-calling | Tool-calling |
| **Format enforced by** | Prompt instruction | Prompt instruction | OpenAI API (model fine-tuning) | vLLM token-level decoding |
| **Model requirement** | Follows text instructions | Follows text instructions | gpt-4o-2024-08-06+ | Any model via vLLM |
| **FORMAT instruction in prompt** | Yes | Yes | No | No |
| **Tool descriptions in prompt** | Yes | No | Yes | Yes |
| **Parse source** | `message.content` (free text) | `message.content` (plain text) | `message.content` (valid JSON) | `message.content` (valid JSON) |
| **Successful parse type** | `AgentStep` | `ParsedText` | `AgentStep` | `AgentStep` |
| **Retry on parse failure** | Yes (BaseAgent retry loop) | Yes (BaseAgent retry loop) | Rare (schema enforced) | Rare (schema enforced) |

---

## Usage

```python
from surgagent.agents import OpenAIAgent, VLLMAgent
from surgagent.agents.structured_output import (
    DirectAnswerContract,
    OpenAIStructuredContract,
    TextJSONContract,
    VLLMGuidedContract,
)

# Default — text-based, works with any model
agent = OpenAIAgent(config={"model": "gpt-4o"})

# OpenAI structured output
agent = OpenAIAgent(
    config={"model": "gpt-4o-2024-08-06"},
    contract=OpenAIStructuredContract(),
)

# No-tool direct-answer baseline
agent = OpenAIAgent(
    config={"model": "gpt-4o", "no_tool": True},
    contract=DirectAnswerContract(),
)

# vLLM guided decoding
agent = VLLMAgent(
    config={"model": "meta-llama/Meta-Llama-3-8B-Instruct", "base_url": "http://localhost:8000/v1"},
    contract=VLLMGuidedContract(backend="xgrammar"),
)
```

---

## Coupling map

```
StructuredOutputContract
        │
        ├── used by: BaseAgent._contract
        │       ├── act()              calls request_kwargs() + parse()
        │       └── _build_system_prompt()  calls system_prompt_suffix()
        │
        ├── reads: ToolSchema          to build prompt text and JSON schemas
        │
        └── produces: AgentStep | ParsedText
```

`StructuredOutputContract` sits entirely inside the agent layer. Tool-calling
paths now normalize model output into `AgentStep(reasoning, action_call)`,
while the environment still only receives the constrained `ActionCall`.
Direct-answer paths surface `ParsedText` through `AgentResponse.parsed_text`
and `AgentResponse.env_action`.

---

## Adding a new contract

Implement three methods and register nothing — `BaseAgent` picks it up via the `contract=` parameter:

```python
from surgagent.agents.structured_output.base import LLMResponse, ParsedText, StructuredOutputContract
from surgagent.core.schema import ActionCall, ActionParseError, ToolSchema

class GeminiStructuredContract(StructuredOutputContract):

    def system_prompt_suffix(self, tools: list[ToolSchema]) -> str:
        # Describe tools in whatever format Gemini responds to best
        ...

    def request_kwargs(self, tools: list[ToolSchema]) -> dict:
        # Add Gemini-specific generation_config or response_schema
        ...

    def parse(self, response: LLMResponse) -> ActionCall | ParsedText | ActionParseError:
        # Read from response.content or response.tool_calls
        ...
```

The three methods are the only integration surface. No changes to `BaseAgent`, `StepEngine`, or any environment code are needed.
