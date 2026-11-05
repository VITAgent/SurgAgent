# Creating Environments

This guide explains how to implement a new SurgAgentGym environment.

Built-in reference variants:

- `SurgAgentGym/SurgAgentGymEnv-v0` for multi-turn tool calling
- `SurgAgentGym/SurgAgentGymNoToolEnv-v0` for a no-tool baseline

---

## Minimal Template

```python
# envs/my_env/env.py
from surgagent.core.env import SurgEnv
from surgagent.core.schema import ParameterSchema
from surgagent.toolbox.base import BaseTool, ToolResult
from surgagent.toolbox.toolbox import Toolbox


class MyTool(BaseTool):
    name        = "my_tool"
    description = "Does something useful."
    parameters  = [
        ParameterSchema(
            name="query",
            type="string",
            description="Input query.",
            required=True,
        )
    ]

    def execute(self, query: str = "") -> ToolResult:
        result = f"processed: {query}"
        return ToolResult(output=result, success=True)


class MyEnv(SurgEnv):

    def _build_toolbox(self) -> Toolbox:
        return Toolbox().register(MyTool())

    def _build_knowledge_base(self):
        return None  # no KB for this env

    def _get_initial_observation(self) -> dict:
        task = self._current_task or {"goal": "Default goal.", "answer": "default"}
        return {"goal": task["goal"]}

    def compute_outcome_reward(self, info: dict) -> float:
        submitted = info.get("tool_result", {}).get("output", "")
        answer = (self._current_task or {}).get("answer", "")
        return 1.0 if answer.lower() in str(submitted).lower() else 0.0
```

### Register it

```python
# envs/__init__.py  (or your package's __init__.py)
from surgagent.core.registry import register
register(
    id="MyProject/MyEnv-v0",
    entry_point="envs.my_env.env:MyEnv",
    max_steps=20,
)
```

### Use it

```python
import surgagent
import envs  # triggers registration

env = surgagent.make("MyProject/MyEnv-v0")
obs, info = env.reset(options={"task": {"goal": "What is X?", "answer": "X"}})
obs, reward, terminated, truncated, info = env.step("my_tool", query="X")
```

---

## Multimodal Observations

If your environment is multimodal, prefer a top-level `media` field for visual
references and keep `context` for structured metadata. The environment should
emit lightweight references; loading files for a specific backend belongs in
the agent layer.

## Implementing Tools

### Declaring parameters with `ParameterSchema`

Every tool must declare its parameters as a **`list[ParameterSchema]`** — the
single source of truth consumed by the LLM prompt builder, the schema
validator in the step engine, and the observation serialiser.

```python
from surgagent.core.schema import ParameterSchema
from surgagent.toolbox.base import BaseTool, ToolResult

class SearchTool(BaseTool):
    name        = "search"
    description = "Search the surgical atlas for a procedure."
    parameters  = [
        ParameterSchema(
            name="procedure",
            type="string",
            description="Procedure name to search.",
            required=True,
        ),
        ParameterSchema(
            name="top_k",
            type="integer",
            description="Number of results to return.",
            required=False,
            default=3,
        ),
    ]

    def execute(self, procedure: str, top_k: int = 3) -> ToolResult:
        results = self.kb.query(procedure, top_k=top_k)  # self.kb is injected
        if not results:
            return ToolResult(success=False, error=f"No results for '{procedure}'")
        return ToolResult(output=results)
```

**`ParameterSchema` fields:**

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Parameter name (valid Python identifier) |
| `type` | `"string"` \| `"integer"` \| `"float"` \| `"boolean"` \| `"array"` \| `"object"` \| `"any"` | Expected type |
| `description` | `str` | Shown in LLM prompt and docs |
| `required` | `bool` | Missing required params → validation error, tool not called |
| `default` | `Any` | Default value (included in JSON Schema) |
| `enum` | `list \| None` | Restrict to allowed values |

### Terminal tools

Set `terminate=True` in `ToolResult` to end the episode immediately:

```python
class SubmitTool(BaseTool):
    name        = "submit"
    description = "Submit the final answer."
    parameters  = [
        ParameterSchema(name="answer", type="string", description="Final answer.", required=True)
    ]

    def execute(self, answer: str = "") -> ToolResult:
        return ToolResult(output=answer, success=True, terminate=True)
```

### Accessing the tool's schema programmatically

```python
tool = SearchTool()
schema = tool.tool_schema          # ToolSchema object

print(schema.to_text())            # plain-text for LLM prompts
print(schema.to_json_schema())     # JSON Schema dict
print(schema.to_openai_function()) # OpenAI function-calling format
```

### Schema validation in the step engine

The step engine validates params **before** calling `execute()`:

```python
obs, reward, terminated, truncated, info = env.step("search")
# missing required 'procedure' → tool not called, success=False

print(info["validation_errors"])   # ["Required parameter 'procedure' is missing."]
print(info["tool_success"])        # False
```

Extra (undeclared) params produce a warning instead of an error:

```python
env.step("search", procedure="cholecystectomy", unknown_param="x")
print(info["validation_warnings"]) # ["Unexpected parameter 'unknown_param'..."]
print(info["tool_success"])        # True  — execution proceeds
```

Enable strict mode to treat extra params as errors:

```python
from surgagent.engine.step_engine import StepEngine

env.engine = StepEngine(env.toolbox, env.knowledge_base, strict=True)
```

---

## Implementing a Knowledge Base

```python
from surgagent.knowledge_base.base import BaseKnowledgeBase

class VectorKB(BaseKnowledgeBase):

    def setup(self):
        from qdrant_client import QdrantClient
        self._client = QdrantClient(url=self.config.get("url", "http://localhost:6333"))
        self._collection = self.config.get("collection_name", "surgagent")

    def reset(self):
        pass  # stateless

    def query(self, query: str, top_k: int = 5):
        # Encode query and issue an ANN search on the collection.
        raise NotImplementedError

    def close(self):
        pass
```

Inject it into the environment by returning it from `_build_knowledge_base()`
and passing it to tools in `_build_toolbox()`:

```python
def _build_toolbox(self) -> Toolbox:
    kb = VectorKB(config={"host": "localhost"})
    self._kb = kb
    return Toolbox().register(SearchTool(knowledge_base=kb))

def _build_knowledge_base(self):
    return self._kb
```

---

## Reward Modules

### Outcome reward (terminal)

Override `compute_outcome_reward(info)` in your environment.  You may also
use the built-in `OutcomeReward`:

```python
from surgagent.reward.outcome import OutcomeReward

class MyEnv(SurgEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._reward_fn = OutcomeReward(strategy="f1")

    def compute_outcome_reward(self, info):
        submitted = info.get("tool_result", {}).get("output", "")
        gt = (self._current_task or {}).get("answer", "")
        return self._reward_fn.score(submitted, gt)
```

### Step-wise reward (dense)

Override `compute_step_reward(obs, info)` for a per-step signal:

```python
from surgagent.reward.stepwise import StepwiseReward

class MyEnv(SurgEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._step_reward = StepwiseReward(step_penalty=-0.02, error_penalty=-0.1)

    def compute_step_reward(self, obs, info):
        return self._step_reward.compute(obs=obs, info=info)
```

---

## Observation Schema

`SurgEnv` exposes an `observation_schema` class attribute that declares the
fields every observation dict must contain.  The default is
`ObservationSchema.base()` (the five fields injected by `_augment_obs`).
Override it in your subclass to document domain-specific fields:

```python
from surgagent.core.schema import ObservationSchema, ParameterSchema

class MyEnv(SurgEnv):
    observation_schema = ObservationSchema.with_extra(
        ParameterSchema(
            name="image",
            type="any",
            description="Current surgical video frame (numpy array).",
            required=True,
        ),
    )
```

Validate a live observation against the schema:

```python
obs, _ = env.reset()
result = env.observation_schema.validate(obs)
assert result.ok, result   # hard errors listed in result.errors
```

---

## Reward Specification

`SurgEnv` exposes a `reward_spec` class attribute as a design-time descriptor.
It does **not** enforce reward values at runtime — it documents intent:

```python
from surgagent.core.schema import RewardSpec

class MyEnv(SurgEnv):
    reward_spec = RewardSpec(
        type="binary",
        range=(0.0, 1.0),
        terminal=True,
        stepwise=False,
        description="1.0 if submitted answer matches ground truth, else 0.0.",
    )
```

The default `RewardSpec()` has `type="unknown"`, acting as a placeholder until
the reward design is finalised.

---

## Wrapper Support

Because `SurgEnv` inherits from `gymnasium.Env`, all standard Gymnasium
wrappers apply:

```python
import gymnasium as gym
from gymnasium.wrappers import TimeLimit

env = surgagent.make("MyProject/MyEnv-v0")
env = TimeLimit(env, max_episode_steps=15)
```
