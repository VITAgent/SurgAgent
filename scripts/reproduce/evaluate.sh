#!/usr/bin/env bash
# Score episodic results into the layout the table and statistics scripts read.
#
# Usage:  scripts/reproduce/evaluate.sh stage1          # results/v0/no_tool -> eval_results/v0/no_tool
#         scripts/reproduce/evaluate.sh stage2 [conds]  # results/v0/<cond>  -> eval_results_hard/v0/<cond>
#   conds (stage2): any of no_tool c1 c2 c2r (default: all present). no_tool here
#   scores the Stage I outputs on the SurgKnowBench-Hard ids (paper Tab. 3, panel A).
#
# Only episodes whose id is in the selected task split are scored, so a results
# file may contain extra records. DATA_PATH must hold the built task files
# (default data); the evaluator writes next to its input first, so results/
# must be writable. Re-running overwrites the metric files.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
STAGE="${1:?usage: evaluate.sh stage1|stage2 [conds...]}"; shift || true
DATA_PATH="${DATA_PATH:-data}"
DATASETS="autolaparo cataract-101 cataracts cholec80-CVS cholec80 cholect50 grasp heichole heico multibypass140 pitvis"

dataset_of() {  # <model>_<dataset>_test.jsonl -> dataset
  local base="${1%_test.jsonl}" ds
  for ds in ${DATASETS}; do [[ "${base}" == *_"${ds}" ]] && { echo "${ds}"; return; }; done
  return 1
}

score() {  # cond task_source out_root mode_args...
  local cond="$1" source="$2" out_root="$3"; shift 3
  local f ds
  for f in results/v0/"${cond}"/*_test.jsonl; do
    [[ -e "${f}" ]] || continue
    ds="$(dataset_of "$(basename "${f}")")" || { echo "skip ${f}" >&2; continue; }
    echo "+ ${f}" >&2
    python scripts/eval_batch.py --benchmark SurgKnowBench --episodic-jsonl "${f}" \
      --data-path "${DATA_PATH}" --dataset "${ds}" --split test --task-source "${source}" \
      --eval-output-root "${out_root}" "$@"
  done
}

case "${STAGE}" in
  stage1) score no_tool main eval_results --no-tool ;;
  stage2)
    conds=("$@"); [[ ${#conds[@]} -eq 0 ]] && conds=(no_tool c1 c2 c2r)
    for c in "${conds[@]}"; do
      case "${c}" in
        no_tool) score no_tool hard eval_results_hard --no-tool ;;
        c1|c2|c2r) score "${c}" hard eval_results_hard --condition "$(echo "${c}" | tr '[:lower:]' '[:upper:]')" ;;
        *) echo "unknown condition ${c}" >&2; exit 1 ;;
      esac
    done ;;
  *) echo "usage: evaluate.sh stage1|stage2 [conds...]" >&2; exit 1 ;;
esac
