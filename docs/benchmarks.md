# Benchmarks

A benchmark bundles a dataset, environment configuration, and evaluation
protocol into a single reusable object.

---

## Running a Benchmark

```python
from benchmarks.surgknow_bench import SurgKnowBench
from surgagent.agents import OpenAIAgent
from surgagent.runners.batch import BatchRunner

# 1. Instantiate the benchmark
benchmark = SurgKnowBench()

# 2. Create the environment (benchmark provides a pre-configured one)
env = benchmark.make_env()

# 3. Create the agent
agent = OpenAIAgent(config={"model": "gpt-4o", "temperature": 0.0})

# 4. Load tasks
tasks = benchmark.load_tasks(split="test")

# 5. Run evaluation
runner = BatchRunner(env=env, agent=agent, n_workers=1)
results = runner.run(tasks=tasks, output_path="results/run1.jsonl")

# 6. Compute metrics
metrics = benchmark.evaluate(results)
print(metrics)
# {
#   "overall": {"total_tasks": 4, ...},
#   "gpt-4o": {
#     "datasets": {
#       "cholect50": {
#         "tasks": {
#           "tool_detection": {
#             "task_level": "L1",
#             "n": 4,
#             "metrics": {
#               "accuracy": 0.75,
#               "precision": 0.8,
#               "recall": 0.75,
#               "f1": 0.7742,
#               "macro_f1": 0.72,
#               "jaccard": 0.6316
#             }
#           }
#         }
#       }
#     }
#   }
# }
```

---

## Via the CLI

```bash
python scripts/run_batch.py \
    --benchmark SurgKnowBench \
    --agent openai \
    --model gpt-4o \
    --condition C0 \
    --visual-config V1 \
    --split test \
    --output results/example.jsonl
```

Condition/visual profiles are loaded from:
- `configs/conditions/<condition>.yaml`
- `configs/visual/<visual-config>.yaml`

The env's runtime switch path is name-based:
`env.configure(condition="C0", visual_config="V1")`.

---

## Creating a New Benchmark

Subclass `BaseBenchmark` and implement `load_tasks` and `evaluate`:

```python
from pathlib import Path
from surgagent.benchmark.base import BaseBenchmark, BenchmarkConfig, TaskInstance

class MySurgBenchmark(BaseBenchmark):
    name = "MySurgBenchmark-v1"

    def __init__(self):
        super().__init__(BenchmarkConfig(
            data_path=Path("data/mysurg"),
            env_id="MyProject/MyEnv-v0",
            max_steps=20,
            splits=["train", "val", "test"],
            metrics=["accuracy", "f1"],
        ))

    def load_tasks(self, split: str = "test") -> list[TaskInstance]:
        records = self.load_jsonl(self.config.data_path / f"{split}.jsonl")
        return [
            TaskInstance(
                id=r["id"],
                data=r,
                metadata={"difficulty": r.get("difficulty", "unknown")},
            )
            for r in records
        ]

    def evaluate(self, results: list[dict]) -> dict:
        n = len(results)
        acc = sum(r["reward"] > 0 for r in results) / n if n else 0.0
        return {"accuracy": acc, "n_tasks": n}
```

---

## JSONL Task Format

Tasks are stored as JSONL files (one JSON object per line).  The minimum
required keys depend on the environment, but a typical surgical Q&A task
looks like:

```jsonl
{"id": "task-001", "goal": "Identify the critical view of safety in cholecystectomy.", "answer": "cystic duct", "difficulty": "medium", "category": "hepatobiliary"}
{"id": "task-002", "goal": "What energy device is commonly used in laparoscopic surgery?", "answer": "electrosurgery", "difficulty": "easy", "category": "instruments"}
```

---

## BenchmarkConfig Reference

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `data_path` | `Path` | `Path("data")` | Root directory for dataset files |
| `env_id` | `str` | `""` | Registry ID of the environment |
| `env_kwargs` | `dict` | `{}` | Extra kwargs forwarded to `make()` |
| `max_steps` | `int` | `20` | Episode step limit |
| `splits` | `list[str]` | `["test"]` | Available dataset splits |
| `metrics` | `list[str]` | `["accuracy"]` | Metric names computed in `evaluate()` |
| `extra` | `dict` | `{}` | Benchmark-specific config |

Load from YAML:

```python
config = BenchmarkConfig.from_yaml("configs/benchmarks/mysurg.yaml")
```

Example YAML:

```yaml
data_path: data/mysurg
env_id: MyProject/MyEnv-v0
max_steps: 20
splits: [train, val, test]
metrics: [accuracy, f1, mean_steps]
extra:
  require_citation: true
```

---

## Parallel Evaluation

```python
runner = BatchRunner(env=env, agent=agent, n_workers=8)
results = runner.run(tasks=tasks)
```

Requires `joblib`:

```bash
pip install "surgagent[parallel]"
```

---

## Result Format

`BatchRunner.run()` returns a `list[EpisodeRecord]`.  Each record is a typed
object but also supports legacy dict-style access for backward compatibility:

```python
from surgagent.core.schema import EpisodeRecord

results: list[EpisodeRecord] = runner.run(tasks=tasks)

ep = results[0]
ep.total_reward      # float  — typed attribute access
ep.n_steps           # int
ep.success           # bool   — total_reward > 0
ep["reward"]         # float  — legacy dict-style access (same as total_reward)
ep["steps"]          # int    — same as n_steps
ep["trajectory"]     # list[dict] — serialised step records
ep.to_dict()         # full serialisation for JSONL output
```

The serialised dict form (written to JSONL by `output_path`) contains:

```python
{
    "task_id": "test-0",
    "idx": 0,
    "reward": 1.0,
    "terminated": True,
    "truncated": False,
    "steps": 2,
    "elapsed": 3.14,
    "trajectory": [
        {
            "step": 0,
            "action": {"action": "perceive", "params": {"frame": "current", "granularity": "coarse"}},
            "direct_answer": None,
            "reward": 0.0,
            "tool_success": True,
        },
        {
            "step": 1,
            "action": {"action": "submit", "params": {"answer": "..."}},
            "direct_answer": None,
            "reward": 1.0,
            "tool_success": True,
        },
    ],
    "chat": [...],     # full conversation history (OpenAI-compatible message dicts)
    "usage": {"prompt_tokens": 320, "completion_tokens": 45, "total_tokens": 365},
}
```

For no-tool runs, trajectory steps keep `"action": null` and store the model's
answer in `"direct_answer"` instead.

---

## Evaluation Output

`SurgKnowBench.evaluate(results)` returns a nested structure:

- `overall`: run coverage only (`total_tasks`, per-dataset episode counts, per-task counts)
- one top-level key per model name from `metadata["model"]`
- inside each model: `datasets[dataset].tasks[task_name]`
- inside each task cell: `task_level`, `n`, and a compact `metrics` dict

Common task families:

- `phase_recognition`, `tool_detection`, `action_recognition`:
  `accuracy`, `precision`, `recall`, `f1`, `macro_f1`, `jaccard`
- `triplet_detection`:
  unprefixed metrics remain full-triplet metrics, and the same metric family is
  also reported separately for `instrument_*`, `verb_*`, and `target_*`
- `tool_localization`:
  `mean_iou`, `precision@0.5`, `recall@0.5`, `f1@0.5`
- rubric / dict tasks such as `cvs_assessment` or `skill_assessment`:
  task-specific per-key metrics

Example `triplet_detection` task cell:

```python
{
    "task_level": "L2",
    "n": 12,
    "metrics": {
        # Full-triplet metrics
        "accuracy": 0.4167,
        "precision": 0.5,
        "recall": 0.4545,
        "f1": 0.4762,
        "macro_f1": 0.4012,
        "jaccard": 0.3125,
        # Component metrics
        "instrument_accuracy": 0.75,
        "instrument_precision": 0.8,
        "instrument_recall": 0.8,
        "instrument_f1": 0.8,
        "instrument_macro_f1": 0.7333,
        "instrument_jaccard": 0.6667,
        "verb_accuracy": 0.5833,
        "verb_precision": 0.6,
        "verb_recall": 0.5455,
        "verb_f1": 0.5714,
        "verb_macro_f1": 0.5111,
        "verb_jaccard": 0.4,
        "target_accuracy": 0.9167,
        "target_precision": 0.9231,
        "target_recall": 1.0,
        "target_f1": 0.96,
        "target_macro_f1": 0.9444,
        "target_jaccard": 0.9231,
    },
}
```

If `episodic_jsonl="results/run1.jsonl"` is passed to `evaluate`, two sidecars
are also written:

- `results/run1_eval.json`: full nested JSON summary
- `results/run1_eval.csv`: one row per `(model, dataset, task)` cell

### Schema validation in results

Each step in `info` (and therefore in the trajectory) also carries:

```python
info["validation_errors"]   # list[str] — hard errors (tool not called if non-empty)
info["validation_warnings"] # list[str] — soft warnings (extra params, etc.)
```

Use these to audit how often the agent emitted malformed or incomplete calls:

```python
n_validation_errors = sum(
    len(step.get("validation_errors", []))
    for result in results
    for step in result["trajectory"]
)
```
