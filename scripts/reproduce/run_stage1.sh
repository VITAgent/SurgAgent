#!/usr/bin/env bash
# Stage I (paper Sec. 4 / App. E.1): zero-shot, no-tool evaluation on the full
# SurgKnowBench test split. One episodic JSONL per (model, dataset).
#
# Output: results/v0/no_tool/<model_tag>_<dataset>_test.jsonl (all tasks of a
# dataset in one file; re-running resumes and skips finished episodes).
#
# Usage:  scripts/reproduce/run_stage1.sh <model_tag> [base_url]
#   open-weight model: base_url of a server started with serve_vllm.sh
#   claude_haiku_4_5 / gpt_4o_mini: needs ANTHROPIC_API_KEY / OPENAI_API_KEY
#
# Env: DATA_PATH (default data), OUT_ROOT (default results/v0/no_tool),
#      PAIRS (space-separated dataset:task subset), N_WORKERS (default 8).
#      MAX_TASKS (cap per task, for smoke tests).
# Frames per multi-frame episode come from the agent config (16; 6 for
# HuatuoGPT-Vision-34B and 8 for InternVL2.5-78B, set by context length).
#
# Task templates: data/<dataset>/templates/ (the Stage II wording). Part of the
# paper's Stage I runs used earlier revisions of the answer-format sentences;
# see docs/known_issues.md and docs/paper_stage1_templates/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/reproduce/_common.sh

TAG="${1:?usage: run_stage1.sh <model_tag> [base_url]}"
BASE_URL="${2:-}"
DATA_PATH="${DATA_PATH:-data}"
OUT_ROOT="${OUT_ROOT:-results/v0/no_tool}"
N_WORKERS="${N_WORKERS:-8}"
read -r -a PAIRS <<< "${PAIRS:-${STAGE1_PAIRS[*]}}"
mkdir -p "${OUT_ROOT}"

for pair in "${PAIRS[@]}"; do
  ds="${pair%%:*}"; task="${pair#*:}"
  cmd=(python scripts/run_batch.py --benchmark SurgKnowBench
       --agent-config "$(agent_config_for "${TAG}")"
       --data-path "${DATA_PATH}" --dataset "${ds}" --task "${task}"
       --split test --task-source main --no-tool --reasoning-mode off
       --n-workers "${N_WORKERS}" --skip-eval
       --output "${OUT_ROOT}/${TAG}_${ds}_test.jsonl")
  [[ -n "${BASE_URL}" ]] && cmd+=(--base-url "${BASE_URL}")
  [[ "${TAG}" == gpt_4o_mini ]] && cmd+=(--max-tokens 1024)
  [[ -n "${MAX_TASKS:-}" ]] && cmd+=(--max-tasks "${MAX_TASKS}")
  if [[ "${ds}:${task}" == cholect50:tool_localization ]]; then
    contract="$(localization_contract_for "${TAG}")"
    [[ -n "${contract}" ]] && cmd+=(--contract "${contract}")
  fi
  echo "+ ${cmd[*]}" >&2
  "${cmd[@]}"
done
