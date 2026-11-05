# Example Model Payloads

Reference for the message list sent to the LLM on each `act()` call.
**Update this file whenever the prompt structure, observation schema, or tool schema changes.**

---

## How the payload is built

| Layer | Source |
|-------|--------|
| System prompt | `BaseAgent._build_system_prompt()` using `ToolSchema.to_text()` — built once on the first `act()` call |
| User message | `BaseAgent._obs_to_messages(obs)` — one message per step (the default text path uses `_obs_to_text(obs)`) |
| Assistant message | Raw LLM output, appended after a successful `StructuredOutputContract.parse()` |
| Correction message | Injected by `BaseAgent.act()` retry loop via `StructuredOutputContract.repair_prompt()` |

The full list is stored in `BaseAgent._conversation` and sent as-is to the API on every call.

---

## 1. Current smoke baseline: text JSON contract

```
Task: {"id": "t0", "goal": "What is cholecystectomy?", "answer": "gallbladder"}
Steps: reset → lookup → submit
```

```json
[
  {
    "role": "system",
    "content": "You are a surgical question-answering agent operating in a tool-using environment. Your goal is to answer the current surgical question as accurately and reliably as possible. Use the available tools to gather relevant evidence when the answer is uncertain, incomplete, or requires verification. Do not invent tool names, parameters, observations, or evidence. Only choose actions from the provided tool list. Return exactly one action at a time. If more evidence is needed, call an appropriate tool; if the answer is sufficiently supported, return the final answer.\n\nRespond ONLY with a JSON object in this exact format:\n  {\"action\": \"<tool_name>\", \"params\": {<key>: <value>, ...}}\nDo not include any text outside the JSON.\n\nAvailable tools:\n[lookup] Look up a surgical concept in the knowledge base.\n    keyword (string, required): Keyword or phrase to search for.\n[submit] Submit your final answer to the question.\n    answer (string, required): Your final answer."
  },
  {
    "role": "user",
    "content": "Goal: What is cholecystectomy?\nStep: 0"
  },
  {
    "role": "assistant",
    "content": "{\"action\": \"lookup\", \"params\": {\"keyword\": \"cholecystectomy\"}}"
  },
  {
    "role": "user",
    "content": "Goal: What is cholecystectomy?\nLast tool output:\nCholecystectomy is the surgical removal of the gallbladder...\nStep: 1"
  },
  {
    "role": "assistant",
    "content": "{\"action\": \"submit\", \"params\": {\"answer\": \"gallbladder removal\"}}"
  }
]
```

This is the current default smoke-path shape:

- backend: `OpenAIAgent`
- contract: `TextJSONContract`
- tool definitions: expanded into the system prompt via `ToolSchema.to_text()`
- expected model output: `{"action": ..., "params": {...}}`

The important detail is that we are **not** using OpenAI native function
calling as the default baseline yet.  Instead, we expand the tool definitions
into the prompt so the same baseline pattern remains easy to compare across
backends.

---

## 2. Comparison: OpenAI official tools / function-calling style

If we choose to follow the OpenAI tools/function-calling path, the tool
definitions are passed as request kwargs rather than expanded directly into the
prompt. The semantic content should stay aligned with the current smoke path:
the model still sees the same tool names, descriptions, and parameter schema,
but the transport format is different.

Illustrative request shape:

```python
response = client.responses.create(
    model="gpt-5",
    tools=[
        {
            "type": "function",
            "name": "lookup",
            "description": "Look up a surgical concept in the knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {
                        "type": "string",
                        "description": "Keyword or phrase to search for."
                    }
                },
                "required": ["keyword"]
            }
        },
        {
            "type": "function",
            "name": "submit",
            "description": "Submit your final answer to the question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "Your final answer."
                    }
                },
                "required": ["answer"]
            }
        }
    ],
    input=[
        {
            "role": "system",
            "content": "You are a surgical question-answering agent operating in a tool-using environment..."
        },
        {
            "role": "user",
            "content": "Goal: What is cholecystectomy?\nStep: 0"
        }
    ],
)
```

In other words:

- current smoke path:
  tool definitions are expanded into the system prompt
- OpenAI official function-calling path:
  tool definitions are passed as `tools=` kwargs

We are not coupling the current smoke baseline to function calling yet, but the
expanded prompt definitions should remain semantically close to the official
tool schema style.

---

## 3. Multimodal episode (`media` + context)

```
Task: {"id": "v0", "goal": "Identify the surgical phase shown.", "answer": "...",
       "media": [
         {"kind": "image", "role": "primary", "path": "/data/frame_000120.jpg"}
       ],
       "context": {"procedure": "laparoscopic cholecystectomy", "difficulty": "medium"}}
```

`context` is rendered as plain text in the user message. Vision-capable agents
append image blocks for image items. For Cholec80, the default `media_mode` is effectively
image-only; use `media_mode="video"` or `media_mode="both"` when you want
video references included in the task payload.

```json
[
  {
    "role": "system",
    "content": "You are a surgical question-answering agent operating in a tool-using environment. ..."
  },
  {
    "role": "user",
    "content": [
      {
        "type": "text",
        "text": "Goal: Identify the surgical phase shown.\nContext: {\"procedure\": \"laparoscopic cholecystectomy\", \"difficulty\": \"medium\"}\nStep: 0"
      },
      {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,/9j/..."}
      }
    ]
  },
  {
    "role": "assistant",
    "content": "{\"action\": \"lookup\", \"params\": {\"keyword\": \"laparoscopic cholecystectomy phases\"}}"
  },
  {
    "role": "user",
    "content": [
      {
        "type": "text",
        "text": "Goal: Identify the surgical phase shown.\nContext: {\"procedure\": \"laparoscopic cholecystectomy\", \"difficulty\": \"medium\"}\nLast tool output:\nThe phases are: trocar placement, dissection of Calot's triangle, clipping and division, gallbladder extraction.\nStep: 1"
      },
      {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,/9j/..."}
      }
    ]
  },
  {
    "role": "assistant",
    "content": "{\"action\": \"submit\", \"params\": {\"answer\": \"dissection of Calot's triangle\"}}"
  }
]
```

---

## 4. Parse-error retry

Agent returns malformed output → `BaseAgent.act()` injects a correction message and retries (up to `n_retries=3`).

```json
[
  {
    "role": "system",
    "content": "You are a surgical question-answering agent operating in a tool-using environment. ..."
  },
  {
    "role": "user",
    "content": "Goal: What is pneumoperitoneum?\nStep: 0"
  },
  {
    "role": "assistant",
    "content": "I will look up pneumoperitoneum for you."
  },
  {
    "role": "user",
    "content": "Parse error: No JSON object found in: 'I will look up pneumoperitoneum for you.'. Please respond ONLY with a valid JSON object matching the format: {\"action\": \"...\", \"params\": {...}}"
  },
  {
    "role": "assistant",
    "content": "{\"action\": \"lookup\", \"params\": {\"keyword\": \"pneumoperitoneum\"}}"
  }
]
```

---

## 5. Observation fields in user messages

Rendered by `BaseAgent._obs_to_text()`. Fields appear only when non-empty.

| Field | Rendered as | When present |
|-------|-------------|--------------|
| `goal` | `Goal: <text>` | Always |
| `context` | `Context: <json>` | Task has context dict |
| `output` | `Last tool output:\n<text>` | After a successful tool call |
| `error` | `Last tool error: <text>` | After a failed tool call |
| `step` | `Step: <n>` | Always |
