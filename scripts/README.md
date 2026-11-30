# Scripts README

This directory contains the runnable entrypoints for inference, deployment, and evaluation.

Old examples that used `sbatch -p major ...` are obsolete on this cluster. Use plain `sbatch ...` unless you intentionally want a specific real partition such as `a100` or `a100mig`.

## Which script to use

- `scripts/run_slurm/run_vllm_*.sh`: run open-source VLMs through the shared vLLM pipeline.
- `scripts/vllm_deployment/serve_vllm_*.sh`: start a standalone vLLM server.
- `scripts/run_slurm/run_gpt4omini.sh`, `run_gpt4o.sh`: run OpenAI models.
- `scripts/run_slurm/run_claudehaiku45.sh`, `run_claudesonnet46.sh`: run Anthropic models.
- `scripts/eval_batch.py`: evaluate one saved rollout JSONL locally.
- `scripts/run_slurm/eval_*.sh`: evaluate saved outputs through Slurm.

## Shared conventions

Most run scripts support the same selectors:

- `DATASET=...`: run one dataset.
- `DATASETS="a b c"`: run multiple datasets.
- `TASK=...`: run one task.
- `TASKS="x y"`: run a specific task list.
- `SPLIT=test`: dataset split. Default is `test`.
- `TASK_SOURCE=debug|main|downsample`: choose which JSONLs to load.
- `MAX_TASKS=N`: cap the number of tasks for a smoke test.
- `MAX_FRAMES=N`: cap visual frames per example.
- `REASONING_MODE=off|on`: toggle step reasoning where supported.
- `CONTRACT=...`: override the backend/model-family output contract when needed.

Mode selection is also shared across the Slurm runners:

- `MODE=C0` means no-tool mode.
- `MODE=C1`, `C2`, `C3`, `C4`, `C-Full` mean tool-mode conditions.
- `NO_TOOL=1` is equivalent to `MODE=C0`.
- If you set both, the scripts normalize them and treat `C0` as no-tool.

Output behavior:

- Debug runs default under `results_debug/v0/...`
- Main and downsample runs default under `results/v0/...`
- No-tool runs write under `.../no_tool/`
- Tool-mode runs write under `.../<condition>/`
- Contract runs keep the same canonical output paths (`.../no_tool/` or `.../<condition>/`); the saved `agent_config.contract` records the active contract.
- Re-running with the same output path resumes automatically by skipping completed task ids already present in the JSONL.

### Required contract for CholecT50 tool localization

`cholect50/tool_localization` uses the model-family grounding contract whenever
that vLLM family has one. The shared vLLM runner auto-selects the contract if
`CONTRACT` is unset; setting `CONTRACT=...` still overrides the inferred value.
These contracts switch the prompt and parser to the coordinate format the model
was trained to emit; plain generic direct-answer output is not the right setting
for these localization runs.

Use this mapping:

| Model family | Models | Required contract |
| --- | --- | --- |
| Qwen3-VL | `Qwen/Qwen3-VL-8B-Instruct`, `Qwen/Qwen3-VL-8B-Thinking`, `Qwen/Qwen3-VL-32B-Instruct` | `qwen_grounding` |
| Qwen2.5-VL / Lingshu | `Qwen/Qwen2.5-VL-7B-Instruct`, `Qwen/Qwen2.5-VL-32B-Instruct`, `Qwen/Qwen2.5-VL-72B-Instruct`, `lingshu-medical-mllm/Lingshu-32B` | `qwen25_grounding` |
| InternVL | `OpenGVLab/InternVL2_5-8B`, `OpenGVLab/InternVL2_5-26B`, `OpenGVLab/InternVL2_5-78B`, `OpenGVLab/InternVL3-14B` | `internvl_grounding` |
| Claude | `claude-haiku-4-5-20251001`, `claude-sonnet-4-6` | `claude_grounding` |

Examples:

```bash
DATASET=cholect50 TASK=tool_localization TASK_SOURCE=downsample NO_TOOL=1 CONTRACT=qwen_grounding sbatch scripts/run_slurm/run_vllm_qwen3vl8b.sh
DATASET=cholect50 TASK=tool_localization TASK_SOURCE=downsample NO_TOOL=1 CONTRACT=qwen25_grounding sbatch scripts/run_slurm/run_vllm_qwen25vl7b.sh
DATASET=cholect50 TASK=tool_localization TASK_SOURCE=downsample NO_TOOL=1 CONTRACT=internvl_grounding sbatch scripts/run_slurm/run_vllm_internvl25_8b.sh
DATASET=cholect50 TASK=tool_localization TASK_SOURCE=downsample NO_TOOL=1 CONTRACT=claude_grounding sbatch scripts/run_slurm/run_claudehaiku45.sh
```

For no-tool runs, these still write to the canonical no-tool output roots,
for example:

- `results/v0/no_tool/qwen3_vl_8b_instruct_cholect50_test.jsonl`
- `results/v0/no_tool/qwen2_5_vl_7b_instruct_cholect50_test.jsonl`
- `results/v0/no_tool/internvl2_5_8b_cholect50_test.jsonl`
- `results/v0/no_tool/claude_haiku_4_5_cholect50_test.jsonl`

## vLLM deployment

Start a standalone vLLM server:

```bash
cd /anvme/workspace/b306dd11-surggym/SurgAgentGym
sbatch scripts/vllm_deployment/serve_vllm_qwen3vl8b_thinking.sh
```

Pin to a specific node:

```bash
cd /anvme/workspace/b306dd11-surggym/SurgAgentGym
sbatch --nodelist=<node> scripts/vllm_deployment/serve_vllm_qwen3vl8b_thinking.sh
```

Override port:

```bash
cd /anvme/workspace/b306dd11-surggym/SurgAgentGym
PORT=8002 sbatch scripts/vllm_deployment/serve_vllm_qwen3vl8b_thinking.sh
```

The deployment helpers cap context length automatically, so you only need `MAX_MODEL_LEN=...` when you intentionally want to override it.

## vLLM inference

The model-specific wrappers such as `run_vllm_qwen3vl8b_thinking.sh` all delegate to the shared `scripts/run_slurm/run_vllm_model.sh`.

Smoke test in no-tool mode:

```bash
MODE=C0 TASK_SOURCE=debug MAX_TASKS=5 DATASETS="cholect50 cholec80-CVS heichole cataract-101" sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
```

Single dataset / single task:

```bash
MODE=C0 TASK_SOURCE=debug DATASET=heichole TASK=skill_assessment sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
```

Tool mode example:

```bash
MODE=C1 TASK_SOURCE=debug DATASET=cholect50 TASK=tool_detection sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
```

For `DATASET=cholect50 TASK=tool_localization`, the shared vLLM runner infers
the required family contract from the table above (`qwen_grounding`,
`qwen25_grounding`, or `internvl_grounding`). You only need `CONTRACT=...` when
you want to override that inference.

Reuse an already-running vLLM server instead of launching a new one:

```bash
MODE=C0 TASK_SOURCE=main START_SERVER=0 BASE_URL=http://<host>:8001/v1 DATASET=heichole sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
```

Useful vLLM-specific knobs:

- `START_SERVER=0`: do not launch a local server inside the job.
- `BASE_URL=http://host:port/v1`: point to an existing server.
- `MODEL=...`: choose the checkpoint when using the shared `run_vllm_model.sh`.
- `PORT=...`: override the default serving port.
- `TP_SIZE=...`: tensor parallel size for serving.

## OpenAI inference

OpenAI runners support both normal online inference and OpenAI Batch API execution.

### GPT-4o-mini online

Smoke test:

```bash
MODE=C0 TASK_SOURCE=debug MAX_TASKS=5 DATASETS="cholect50 cholec80-CVS heichole cataract-101" sbatch scripts/run_slurm/run_gpt4omini.sh
```

Single dataset / single task:

```bash
MODE=C0 TASK_SOURCE=debug DATASET=heichole TASK=skill_assessment sbatch scripts/run_slurm/run_gpt4omini.sh
```

Tool mode:

```bash
MODE=C1 TASK_SOURCE=debug DATASET=cholect50 TASK=tool_detection sbatch scripts/run_slurm/run_gpt4omini.sh
```

### GPT-4o-mini through OpenAI Batch

Batch mode is intended for C0 / no-tool direct-answer runs.

```bash
MODE=C0 OPENAI_EXECUTION=batch TASK_SOURCE=debug MAX_TASKS=5 DATASETS="cholect50 cholec80-CVS heichole cataract-101" sbatch scripts/run_slurm/run_gpt4omini.sh
```

Single dataset / single task through Batch:

```bash
MODE=C0 OPENAI_EXECUTION=batch TASK_SOURCE=debug DATASET=cholect50 TASK=triplet_detection sbatch scripts/run_slurm/run_gpt4omini.sh
```

Reduce status polling frequency:

```bash
MODE=C0 OPENAI_EXECUTION=batch OPENAI_BATCH_POLL_INTERVAL=60 TASK_SOURCE=main DATASET=heichole TASK=skill_assessment sbatch scripts/run_slurm/run_gpt4omini.sh
```

### GPT-4o online / batch

The same patterns apply to `run_gpt4o.sh`:

```bash
MODE=C0 TASK_SOURCE=debug MAX_TASKS=5 DATASET=cholect50 sbatch scripts/run_slurm/run_gpt4o.sh
```

```bash
MODE=C0 OPENAI_EXECUTION=batch TASK_SOURCE=debug DATASET=cholect50 TASK=triplet_detection sbatch scripts/run_slurm/run_gpt4o.sh
```

Required environment:

- `OPENAI_API_KEY` must be set in the job environment.

Useful OpenAI-specific knobs:

- `OPENAI_EXECUTION=online|batch`
- `OPENAI_BATCH_POLL_INTERVAL=30`
- `OPENAI_BATCH_COMPLETION_WINDOW=24h`
- `AGENT_CONFIG=configs/agents/gpt_4o_mini.yaml` or `gpt_4o.yaml`

## Claude inference

Claude runners use the same dataset/task/mode conventions as the OpenAI scripts, but always go through `scripts/run_batch.py`.

Claude Sonnet 4.6 smoke test:

```bash
MODE=C0 TASK_SOURCE=debug MAX_TASKS=5 DATASET=cholect50 sbatch scripts/run_slurm/run_claudesonnet46.sh
```

Claude Sonnet 4.6 full dataset example:

```bash
MODE=C0 TASK_SOURCE=main DATASETS="cataract-101 cataracts cholec80-CVS cholect50 heichole cholec80 autolaparo multibypass140 grasp pitvis heico" sbatch scripts/run_slurm/run_claudesonnet46.sh
```

Claude Haiku 4.5 example:

```bash
MODE=C0 TASK_SOURCE=debug MAX_TASKS=5 DATASET=cholect50 sbatch scripts/run_slurm/run_claudehaiku45.sh
```

For Claude `cholect50/tool_localization`, use `CONTRACT=claude_grounding`.

Required environment:

- `ANTHROPIC_API_KEY` must be set in the job environment.

## Local Python entrypoints

Run one inference command locally without the Slurm wrapper:

```bash
python scripts/run_batch.py \
  --benchmark SurgKnowBench \
  --agent-config configs/agents/gpt_4o_mini.yaml \
  --model gpt-4o-mini \
  --data-path data \
  --dataset cholect50 \
  --task triplet_detection \
  --split test \
  --task-source debug \
  --reasoning-mode off \
  --max-frames 16 \
  --no-tool \
  --skip-eval \
  --output results_debug/v0/no_tool/gpt_4o_mini_cholect50_test.jsonl
```

Run the OpenAI batch loop locally:

```bash
python scripts/run_openai_batch_loop.py \
  --benchmark SurgKnowBench \
  --agent-config configs/agents/gpt_4o_mini.yaml \
  --model gpt-4o-mini \
  --data-path data \
  --dataset cholect50 \
  --task triplet_detection \
  --split test \
  --task-source debug \
  --reasoning-mode off \
  --output results_debug/v0/no_tool/gpt_4o_mini_cholect50_test.jsonl
```

## Evaluation

Evaluate one saved rollout JSONL locally:

```bash
python scripts/eval_batch.py \
  --benchmark SurgKnowBench \
  --episodic-jsonl results_debug/v0/no_tool/gpt_4o_mini_cholect50_test.jsonl \
  --data-path data \
  --dataset cholect50 \
  --split test \
  --no-tool
```

Tool-mode evaluation example:

```bash
python scripts/eval_batch.py \
  --benchmark SurgKnowBench \
  --episodic-jsonl results_debug/v0/c1/qwen3_vl_8b_instruct_cholect50_test.jsonl \
  --data-path data \
  --dataset cholect50 \
  --split test \
  --condition C1
```

Evaluation outputs are written under dedicated eval roots instead of next to the rollout JSONL:

- `results/v0/no_tool/foo.jsonl` -> `eval_results/v0/no_tool/foo_eval.json`
- `results_debug/v0/no_tool/foo.jsonl` -> `eval_results_debug/v0/no_tool/foo_eval.json`

Slurm evaluation examples:

```bash
TASK_SOURCE=debug NO_TOOL=1 DATASETS="cholect50 cholec80-CVS heichole cataract-101" sbatch scripts/run_slurm/eval_gpt4omini.sh
```

```bash
TASK_SOURCE=main NO_TOOL=1 DATASETS="cholect50 cholec80-CVS heichole cataract-101" sbatch scripts/run_slurm/eval_qwen3vl8b_thinking.sh
```

## Resume behavior

Resume is automatic as long as you rerun with the same output path.

- `scripts/run_batch.py` loads the existing episodic JSONL and skips completed task ids.
- `scripts/run_openai_batch_loop.py` also persists task-scoped batch sidecars under `.batch/` next to the output JSONL.
- If the pending task set changes, the OpenAI batch state is refreshed instead of silently reusing stale state.

If you need a clean rerun, change `OUTPUT_PATH` or `OUTPUT_ROOT` so the job writes to a fresh location.

```bash
MODE=C0 SPLIT=test TASK_SOURCE=debug REASONING_MODE=off MAX_FRAMES=32 DATASETS="cholect50 cholec80-CVS heichole cataract-101" sbatch scripts/run_slurm/run_gpt4omini.sh
```

## eval later for gpt-4o-mini

Submit one Slurm job to evaluate all four GPT-4o-mini debug no-tool outputs:

```bash
MODE=C0 TASK_SOURCE=debug DATASETS="cholect50 cholec80-CVS heichole cataract-101" sbatch scripts/run_slurm/eval_gpt4omini.sh
```

Submit one Slurm job to evaluate all four GPT-4o-mini main no-tool outputs:

```bash
MODE=C0 TASK_SOURCE=main DATASETS="cholect50 cholec80-CVS heichole cataract-101" sbatch scripts/run_slurm/eval_gpt4omini.sh
```

Evaluate all four debug no-tool outputs:

```bash
for ds in cholect50 cholec80-CVS heichole cataract-101; do
  python scripts/eval_batch.py \
    --benchmark SurgKnowBench \
    --episodic-jsonl "results_debug/v0/no_tool/gpt_4o_mini_${ds}_test.jsonl" \
    --data-path /anvme/workspace/b306dd11-surggym/SurgAgentGym/data \
    --dataset "$ds" \
    --split test \
    --no-tool
done
```

This folder now contains the formal no-tool Slurm entry points.
They now run inference only by default; evaluation can be launched later from
the saved episodic JSONL.

All commands below are meant to be submitted from:

```bash
cd /anvme/workspace/b306dd11-surggym/SurgAgentGym
```

## Available Jobs

### 1. Qwen3-VL-8B thinking vLLM runner

Script:
[`run_vllm_qwen3vl8b_thinking.sh`](/anvme/workspace/b306dd11-surggym/SurgAgentGym/scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh)

Default behavior: this single job first checks whether `BASE_URL` is already
serving a ready vLLM endpoint for `Qwen/Qwen3-VL-8B-Instruct`. If yes, it
reuses that server; otherwise it launches a local vLLM server on the assigned
node, waits for readiness, then runs `scripts/run_batch.py` for the experiment
mode you pass in.

Examples:

```bash
CONDITION=C0 DATASET=cholect50 sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
CONDITION=C1 DATASET=heichole TASK=skill_assessment sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
NO_TOOL=1 DATASET=cholec80-CVS sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
TASK_SOURCE=debug NO_TOOL=1 DATASET=cholec80-CVS sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
TASK_SOURCE=debug NO_TOOL=1 DATASETS="cholect50 cholec80-CVS heichole cataract-101" sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
```

This script automatically:

- deploys or reuses the vLLM server for `Qwen/Qwen3-VL-8B-Instruct`
- points `run_batch.py` at the resolved `base_url`
- runs inference only with `--skip-eval`
- when `TASK`/`TASKS` are omitted, it auto-discovers all tasks under the selected dataset + split that match `TASK_SOURCE`

- [`logs/vllm_deployment`](/anvme/workspace/b306dd11-surggym/SurgAgentGym/logs/vllm_deployment)

Typical inference outputs go to:

- `results/v0/<condition>/<model>_<dataset>_<split>.jsonl`
- `results/v0/no_tool/<model>_<dataset>_<split>.jsonl` when `NO_TOOL=1`
- `results_debug/v0/...` when `TASK_SOURCE=debug`

The agent config defaults to `MAX_FRAMES=8`, so only set `MAX_FRAMES` when you intentionally want a non-default frame budget.

### 2. GPT-4o-mini runner

Script:
[`run_gpt4omini.sh`](/anvme/workspace/b306dd11-surggym/SurgAgentGym/scripts/run_slurm/run_gpt4omini.sh)

Default behavior: this script runs GPT-4o-mini inference only and leaves eval
to `scripts/eval_batch.py`. It supports the same dataset/task/task-source
workflow as the Qwen3 runner, but does not need local model deployment.

Examples:

```bash
MODE=C0 TASK_SOURCE=debug DATASETS="cholect50 cholec80-CVS heichole cataract-101" sbatch scripts/run_slurm/run_gpt4omini.sh
MODE=C1 TASK_SOURCE=main DATASET=heichole TASK=skill_assessment sbatch scripts/run_slurm/run_gpt4omini.sh
MODE=C0 OPENAI_EXECUTION=batch TASK_SOURCE=debug DATASET=cholect50 TASK=triplet_detection sbatch scripts/run_slurm/run_gpt4omini.sh
```

Before running, export your key:

```bash
export OPENAI_API_KEY=...
```

Default outputs:

- [`results/v0/no_tool/gpt_4o_mini_cholect50_test.jsonl`](/anvme/workspace/b306dd11-surggym/SurgAgentGym/results/v0/no_tool/gpt_4o_mini_cholect50_test.jsonl)
- [`logs/tasks`](/anvme/workspace/b306dd11-surggym/SurgAgentGym/logs/tasks)
- [`logs/slurm`](/anvme/workspace/b306dd11-surggym/SurgAgentGym/logs/slurm)

## Runtime Overrides

The Qwen3-VL-8B runner accepts experiment overrides:

```bash
CONDITION=C2 sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
VISUAL_CONFIG=V2 sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
DATASET=heichole TASK=calot_skill_assessment sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
DATASETS="cholect50 cholec80-CVS heichole cataract-101" sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
NO_TOOL=1 sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
TASK_SOURCE=debug sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
TASK_SOURCE=main sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
MAX_FRAMES=8 sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
MAX_TASKS=10 sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
```

It also accepts server overrides:

```bash
PORT=8002 sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
MAX_MODEL_LEN=64000 sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
START_SERVER=0 BASE_URL=http://<host>:8001/v1 sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
```

The GPT-4o-mini runner accepts analogous experiment overrides:

```bash
DATASETS="cholect50 cholec80-CVS heichole cataract-101" sbatch scripts/run_slurm/run_gpt4omini.sh
TASK_SOURCE=debug sbatch scripts/run_slurm/run_gpt4omini.sh
MODE=C0 sbatch scripts/run_slurm/run_gpt4omini.sh
MODE=C1 sbatch scripts/run_slurm/run_gpt4omini.sh
TASK=skill_assessment sbatch scripts/run_slurm/run_gpt4omini.sh
TASKS="tool_detection phase_recognition" sbatch scripts/run_slurm/run_gpt4omini.sh
MAX_FRAMES=32 sbatch scripts/run_slurm/run_gpt4omini.sh
MAX_TASKS=10 sbatch scripts/run_slurm/run_gpt4omini.sh
OPENAI_EXECUTION=batch sbatch scripts/run_slurm/run_gpt4omini.sh
OPENAI_BATCH_POLL_INTERVAL=60 sbatch scripts/run_slurm/run_gpt4omini.sh
```

To evaluate an existing rollout later:

```bash
python scripts/eval_batch.py \
  --benchmark SurgKnowBench \
  --episodic-jsonl results/v0/no_tool/<model>_<dataset>_<split>.jsonl \
  --data-path /anvme/workspace/b306dd11-surggym/SurgAgentGym/data \
  --dataset <dataset> \
  --split <split> \
  --no-tool
```

You can also override the output root:

```bash
OUTPUT_ROOT=results/v0/no_tool sbatch <script>
```

## Notes

- Prefer [`run_vllm_qwen3vl8b_thinking.sh`](/anvme/workspace/b306dd11-surggym/SurgAgentGym/scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh) for the current Qwen3-VL-8B thinking experiments
- Prefer [`run_gpt4omini.sh`](/anvme/workspace/b306dd11-surggym/SurgAgentGym/scripts/run_slurm/run_gpt4omini.sh) for GPT-4o-mini `MODE=C0/C1/C2/...` experiments and OpenAI Batch `C0` runs
- Use `DATASET=...` for one dataset or `DATASETS="..."` for a multi-dataset run in one job
- Use `TASK=...` for one task, `TASKS="..."` for an explicit list, or omit both to auto-run all tasks for each dataset
- `MODE=C0` is the default no-tool path; `MODE=C1` and above enable tool use according to the selected condition
- `OPENAI_EXECUTION=batch` is supported only for OpenAI `MODE=C0` runs and writes raw batch artifacts under `results/.../batch/`
- `TASK_SOURCE=debug` writes to `results_debug/` by default so pilot runs stay separate
- Omit `MAX_TASKS` to run the full selected split; set it only when you want to cap the run
- By default, each job discovers all tasks under `data/<dataset>/<split>/*.jsonl`
- No-tool results now live under `results/v0/no_tool/{model}_{dataset}_{split}.jsonl`
- Slurm stdout/stderr lives under `logs/slurm/`
- vLLM server logs live under `logs/vllm_deployment/`
- Per-task logs live under `logs/tasks/`
- Failure summaries live under `logs/failures/`
- The shared JSONL layout requires exactly one `reasoning_mode` per run


# no-tool mode
## debug for vllm

```bash
SPLIT=test TASK_SOURCE=debug NO_TOOL=1 REASONING_MODE=off MAX_TASKS=5 DATASETS="cholect50 cholec80-CVS heichole cataract-101" sbatch scripts/run_slurm/run_vllm_qwen3vl8b_thinking.sh
```
