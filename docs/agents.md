# Agents

Agents implement the decision-making loop: they receive observations from the
environment and emit either structured tool calls or direct answers, depending
on the active mode.

---

## Built-in Agents

| Class | Backend | When to use |
|-------|---------|-------------|
| `OpenAIAgent` | OpenAI API, Azure OpenAI, any OpenAI-compatible endpoint | Production evaluation, GPT-4o |
| `VLLMAgent` | vLLM online serving | Local/on-premise open models |
| `HFAgent` | HuggingFace `transformers` | Offline / air-gapped, fine-tuned models |

---

## OpenAI Agent

The current **smoke path** for M2 is the OpenAI text agent:

- default contract: `TextJSONContract`
- current action flow: `lookup` for tool use, `submit` for final answer
- OpenAI carrier: `/responses` by default, with `chat.completions` fallback
- goal: establish a minimal stable tool-using + question-answering path before
  broader benchmark or multimodal work

This is intentionally not the final agent design. It is the easiest-to-run
baseline path for early prompt and contract iteration.

The task framing itself lives at the shared agent layer: the default baseline
prompt treats the model as a surgical question-answering agent in a tool-using
environment. Backend-specific classes such as `OpenAIAgent` supply the API
transport, while the default prompt semantics remain backend-agnostic.

```python
from surgagent.agents import OpenAIAgent

agent = OpenAIAgent(config={
    "model": "gpt-4o",
    "temperature": 0.0,
    "max_tokens": 1024,
    "n_retries": 3,
    "api_mode": "responses",  # "responses" | "chat" | "auto"
    "prompt_caching": True,   # optional; OpenAI caches eligible prefixes automatically
    # api_key defaults to OPENAI_API_KEY env var
})
```

### Azure OpenAI

```python
agent = OpenAIAgent(config={
    "model": "gpt-4o",
    "api_key": "<azure-key>",
    "base_url": "https://<your-resource>.openai.azure.com/",
    "api_version": "2024-02-01",
})
```

### OpenAI-compatible endpoint (Ollama, LiteLLM, …)

```python
agent = OpenAIAgent(config={
    "model": "llama3",
    "base_url": "http://localhost:11434/v1",
    "api_key": "EMPTY",
})
```

---

## vLLM Agent

`VLLMAgent` is the local open-model path. It now defaults to
`VLLMGuidedContract`, so action JSON is constrained through vLLM's
`guided_json` decoding instead of prompt-only formatting.

Start the vLLM server first:

```bash
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-VL-8B-Instruct \
    --port 8000 \
    --max-model-len 96000
```

Then create the agent:

```python
from surgagent.agents import VLLMAgent

agent = VLLMAgent(config={
    "model": "Qwen/Qwen2.5-VL-3B-Instruct",
    "base_url": "http://localhost:8000/v1",  # default
    "api_key": "EMPTY",                      # default
    "vision": True,                          # send image/video_frames blocks
    "guided_decoding_backend": "xgrammar",  # optional
    "temperature": 0.0,
})
```

Template configs for multimodal local models live in:

- `configs/agents/vllm_llava.yaml`
- `configs/agents/vllm_internvl.yaml`

---

## HuggingFace Agent (local)

```python
from surgagent.agents import HFAgent

agent = HFAgent(config={
    "model": "meta-llama/Meta-Llama-3-8B-Instruct",
    "device": "cuda",
    "load_in_4bit": True,   # BitsAndBytes 4-bit quantisation
    "max_new_tokens": 512,
    "temperature": 0.0,
    "do_sample": False,
})
```

Install extras:

```bash
pip install "surgagent[hf-quant]"
```

---

## Custom Agents

Subclass `BaseAgent` and implement `_call_llm`. The base class handles
everything else: system prompt construction from `ToolSchema` objects,
contract-driven parsing, retry logic, and usage accounting.

```python
from surgagent.agents.base import BaseAgent
from surgagent.agents.structured_output.base import LLMResponse

class MyCustomAgent(BaseAgent):

    def _call_llm(self, messages: list[dict]) -> tuple[LLMResponse, dict]:
        # Call your LLM here; return (LLMResponse, usage_dict)
        raw = my_llm_client.generate(messages)
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        return LLMResponse(content=raw), usage
```

---

## Agent Output Format

In tool-calling modes, the constrained action schema remains:

```json
{"action": "lookup", "params": {"keyword": "cholecystectomy"}}
```

Reasoning is now treated as a **step-level rationale**, not as part of the
constrained `ActionCall` object. In the default text contract, the model may
optionally emit one short reasoning line before the JSON action:

```text
Reasoning: Some evidence is still missing, so I should call lookup.
{"action": "lookup", "params": {"keyword": "cholecystectomy"}}
```

This keeps free-form CoT separate from the narrow action schema that the
environment validates and executes.

For the current smoke version, the practical minimal action schema is:

- tool use:
  `{"action": "lookup", "params": {"keyword": "<query>"}}`
- final answer:
  `{"action": "submit", "params": {"answer": "<answer>"}}`

Parsing is handled by the active structured-output contract — **not** ad-hoc
regex in the agent. In the default tool-calling mode, parsing is delegated to
`ActionCall.parse()` (in `surgagent/core/schema.py`), which tolerates:

- Markdown code fences (`` ```json ... ``` ``)
- Extra whitespace
- Prose before/after the JSON object (first `{...}` block is extracted)

On parse failure the agent retries up to `n_retries` times, appending the
error back to the conversation so the model can self-correct.

### `AgentResponse`

`act()` always returns an `AgentResponse`:

```python
response = agent.act(obs)

response.action      # str | None — tool name in tool mode
response.env_action  # str — string passed into env.step()
response.params      # dict — parameters
response.reasoning   # str | None — step-level rationale, when present
response.raw         # str  — raw LLM text before parsing
response.raw_request # list[dict] — exact request payload sent to the backend
response.usage       # dict — {"prompt_tokens": …, "completion_tokens": …}
response.is_error    # bool — True if parsing failed after all retries
response.parsed_text # str — populated in no-tool mode
response.action_call # ActionCall | None — populated in tool-calling mode
```

Internally, tool-calling responses are normalized into a step-level wrapper:

```python
AgentStep(
    reasoning="brief rationale" | None,
    action_call=ActionCall(...),
    raw="raw model output",
)
```

This gives the runner a place to log rationale and raw model I/O without
widening the constrained action schema.

`reasoning` is controlled by `config["reasoning_mode"]`:

- `"off"`: omit step-level reasoning from the active contract
- `"on"`: request step-level reasoning alongside the action or direct answer

### Working with `ActionCall` directly

```python
from surgagent.core.schema import ActionCall, ActionParseError

result = ActionCall.parse('{"action": "lookup", "params": {"keyword": "trocar"}}')

if isinstance(result, ActionCall):
    print(result.action)   # "lookup"
    print(result.params)   # {"keyword": "trocar"}
    print(result.to_json()) # '{"action": "lookup", "params": {"keyword": "trocar"}}'
else:
    print(result.reason)   # parse error description
```

### No-tool mode

For direct-answer baselines such as `SurgAgentGym/SurgAgentGymNoToolEnv-v0`,
set `no_tool=True` in the agent config:

```python
from surgagent.agents import OpenAIAgent

agent = OpenAIAgent(config={
    "model": "gpt-4o",
    "temperature": 0.0,
    "no_tool": True,
    "reasoning_mode": "on",
    "prompt_caching": {"key": "cholect50-tool-detection", "retention": "24h"},
})
```

In this mode, `response.action` is `None`, `response.parsed_text` carries the
parsed answer text, `response.env_action` is the string passed to the
environment, `response.params` is empty, and `response.action_call` is `None`.
When `reasoning_mode="on"`, `response.reasoning` carries the parsed rationale
from the same model response.

### Prompt caching

`prompt_caching` is a shared config knob exposed on the cloud backends:

- `OpenAIAgent`: OpenAI prompt caching is automatic for eligible prompts; the
  config optionally forwards `prompt_cache_key` and `prompt_cache_retention`
  (`"in_memory"` or `"24h"`).
- `ClaudeAgent`: setting `prompt_caching=True` enables Anthropic automatic
  caching with top-level `cache_control={"type": "ephemeral"}`. You can pass a
  dict such as `{"ttl": "1h"}` to request the 1-hour cache tier.

Provider-specific cache metrics are preserved in `response.usage` /
`agent.total_usage`, for example `cached_prompt_tokens` on OpenAI and
`cache_creation_input_tokens` / `cache_read_input_tokens` on Claude.

---

## Customising the System Prompt

Override `_build_system_prompt` or pass `"system_prompt"` in the config.
The default prompt uses `ToolSchema.to_text()` to describe each tool.

The default smoke-version system prompt is surgical-task specific: it frames
the model as a surgical QA agent, asks it to use the available tools when
needed, and requires one structured action at a time.

```python
agent = OpenAIAgent(config={
    "model": "gpt-4o",
    "system_prompt": (
        "You are a surgical AI assistant. "
        "Always call 'lookup' before 'submit'. "
        "{ACTION_FORMAT}"   # placeholder is replaced with the standard JSON format instruction
    ),
})
```

`{ACTION_FORMAT}` is replaced with the canonical format instruction:
```
First, optionally give a brief rationale for the next action using the format:
  Reasoning: <brief rationale>
Then respond with ONLY one JSON object in this exact format:
  {"action": "<tool_name>", "params": {<key>: <value>, ...}}
If you include a reasoning line, keep it short and focused on why the next action is appropriate.
Do not include any text after the JSON object.
```

### Using OpenAI native function-calling

If you want to pass tools as structured `tools=[...]` instead of text
descriptions, use the helper on `BaseAgent`:

```python
system_prompt, openai_tools = agent._build_system_prompt_openai_functions(
    env.tool_schemas   # list[ToolSchema]
)

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "system", "content": system_prompt}, ...],
    tools=openai_tools,
)
```
