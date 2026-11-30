#!/usr/bin/env bash
# Stage II (paper Sec. 5 / App. E.2-E.3): agentic evaluation on
# SurgKnowBench-Hard (952 episodes) in SurgAgentGym.
#
# Usage:  scripts/reproduce/run_stage2.sh <model_tag> <condition> [base_url]
#   condition: C2  = perceive + retrieve + submit (main Stage II setting)
#              C1  = perceive + submit
#              C2R = retrieve + submit
#   C2 / C2R need the SurgWiki index: a Qdrant server (export QDRANT_URL) or
#   the locally built index (docs/reproduce.md, "SurgWiki"). perceive runs
#   SAM 2 on the local GPU.
#
# Env: DATA_PATH (default data), OUT_ROOT (default results/v0/<condition lower>),
#      PAIRS (dataset:task subset), N_WORKERS (default 4).
# Paper settings: V1 perception backend, reasoning on, plan-loop CoT prompt,
# at most 4 frames per episode, temperature 0, max_tokens 2048.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/reproduce/_common.sh

TAG="${1:?usage: run_stage2.sh <model_tag> <C1|C2|C2R> [base_url]}"
COND="${2:?usage: run_stage2.sh <model_tag> <C1|C2|C2R> [base_url]}"
BASE_URL="${3:-}"
case "${COND}" in C1|C2|C2R) ;; *) echo "condition must be C1, C2 or C2R" >&2; exit 1 ;; esac
LOCAL_INDEX=surgagent/knowledge_base/data/derived/kb_v2/output/index/qdrant
if [[ "${COND}" != C1 && -z "${QDRANT_URL:-}" && ! -d "${LOCAL_INDEX}" ]]; then
  echo "${COND} needs the SurgWiki index: set QDRANT_URL or build ${LOCAL_INDEX} (docs/reproduce.md)." >&2
  exit 1
fi
DATA_PATH="${DATA_PATH:-data}"
OUT_ROOT="${OUT_ROOT:-results/v0/$(echo "${COND}" | tr '[:upper:]' '[:lower:]')}"
N_WORKERS="${N_WORKERS:-4}"
read -r -a PAIRS <<< "${PAIRS:-${STAGE2_PAIRS[*]}}"
mkdir -p "${OUT_ROOT}"

for pair in "${PAIRS[@]}"; do
  ds="${pair%%:*}"; task="${pair#*:}"
  cmd=(python scripts/run_batch.py --benchmark SurgKnowBench
       --agent-config "$(agent_config_for "${TAG}")"
       --data-path "${DATA_PATH}" --dataset "${ds}" --task "${task}"
       --split test --task-source hard
       --condition "${COND}" --visual-config V1
       --reasoning-mode on --enable-cot-prompt --max-frames 4
       --n-workers "${N_WORKERS}" --skip-eval
       --output "${OUT_ROOT}/${TAG}_${ds}_test.jsonl")
  [[ -n "${BASE_URL}" ]] && cmd+=(--base-url "${BASE_URL}")
  [[ -n "${MAX_TASKS:-}" ]] && cmd+=(--max-tasks "${MAX_TASKS}")
  if [[ "${ds}:${task}" == cholect50:tool_localization ]]; then
    contract="$(localization_contract_for "${TAG}")"
    [[ -n "${contract}" ]] && cmd+=(--contract "${contract}")
  fi
  echo "+ ${cmd[*]}" >&2
  "${cmd[@]}"
done
