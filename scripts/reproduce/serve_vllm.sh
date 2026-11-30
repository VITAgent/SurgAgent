#!/usr/bin/env bash
# Serve one of the paper's open-weight backbones with the vLLM settings used
# for the reported runs (vLLM 0.11.0, torch 2.8, A100 80 GB).
#
# Usage:  scripts/reproduce/serve_vllm.sh <model_tag> [port]
#   e.g.  scripts/reproduce/serve_vllm.sh qwen3_vl_32b_instruct 8009
#
# <model_tag> is the suffix of configs/agents/vllm_<model_tag>.yaml. The server
# listens on 127.0.0.1:<port>; pass http://127.0.0.1:<port>/v1 as BASE_URL to
# run_stage1.sh / run_stage2.sh. Extra vLLM arguments can be appended through
# VLLM_EXTRA_ARGS. Tensor-parallel sizes assume 80 GB GPUs.
set -euo pipefail

TAG="${1:?usage: serve_vllm.sh <model_tag> [port]}"
PORT="${2:-8000}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

TP=1
MAX_LEN=""
EXTRA=()
MM16='{"image":16,"video":0}'
case "${TAG}" in
  qwen2_5_vl_7b_instruct)   MODEL="Qwen/Qwen2.5-VL-7B-Instruct" ;;
  qwen2_5_vl_32b_instruct)  MODEL="Qwen/Qwen2.5-VL-32B-Instruct"; TP=2; MAX_LEN=96000; EXTRA+=(--max-num-seqs 16) ;;
  qwen2_5_vl_72b_instruct)  MODEL="Qwen/Qwen2.5-VL-72B-Instruct"; TP=4; MAX_LEN=96000; EXTRA+=(--max-num-seqs 4) ;;
  qwen3_vl_8b_instruct)     MODEL="Qwen/Qwen3-VL-8B-Instruct"; EXTRA+=(--limit-mm-per-prompt "${MM16}") ;;
  qwen3_vl_8b_instruct_thinking)
                            MODEL="Qwen/Qwen3-VL-8B-Thinking"; MAX_LEN=96000; EXTRA+=(--max-num-seqs 64 --limit-mm-per-prompt "${MM16}") ;;
  qwen3_vl_32b_instruct)    MODEL="Qwen/Qwen3-VL-32B-Instruct"; TP=2; MAX_LEN=96000; EXTRA+=(--max-num-seqs 4 --limit-mm-per-prompt "${MM16}") ;;
  internvl2_5_8b)           MODEL="OpenGVLab/InternVL2_5-8B"; EXTRA+=(--trust-remote-code --limit-mm-per-prompt "${MM16}" --chat-template-content-format string) ;;
  internvl2_5_26b)          MODEL="OpenGVLab/InternVL2_5-26B"; MAX_LEN=96000; EXTRA+=(--trust-remote-code --limit-mm-per-prompt "${MM16}" --chat-template-content-format string) ;;
  internvl2_5_78b)          MODEL="OpenGVLab/InternVL2_5-78B"; TP=4; MAX_LEN=96000; EXTRA+=(--trust-remote-code --max-num-seqs 64 --limit-mm-per-prompt "${MM16}" --chat-template-content-format string) ;;
  internvl3_14b)            MODEL="OpenGVLab/InternVL3-14B"; EXTRA+=(--trust-remote-code --limit-mm-per-prompt "${MM16}" --chat-template-content-format string) ;;
  pixtral_12b_2409)         MODEL="mistralai/Pixtral-12B-2409"; EXTRA+=(--tokenizer-mode mistral) ;;
  gemma_3_27b_it)           MODEL="google/gemma-3-27b-it"; EXTRA+=(--max-num-seqs 64) ;;
  medgemma_27b_it)          MODEL="google/medgemma-27b-it"; EXTRA+=(--max-num-seqs 64) ;;
  lingshu_32b)              MODEL="lingshu-medical-mllm/Lingshu-32B"; TP=2; MAX_LEN=96000; EXTRA+=(--trust-remote-code --max-num-seqs 16) ;;
  huatuogpt_vision_34b_hf)  MODEL="FreedomIntelligence/HuatuoGPT-Vision-34B-hf"; TP=2; MAX_LEN=96000
                            EXTRA+=(--max-num-seqs 8 --chat-template "${REPO_ROOT}/configs/chat_templates/huatuogpt_vision_34b_hf.jinja") ;;
  *) echo "Unknown model tag: ${TAG} (see configs/agents/vllm_*.yaml)" >&2; exit 1 ;;
esac

CMD=(python -m vllm.entrypoints.openai.api_server
     --model "${MODEL}" --host 127.0.0.1 --port "${PORT}"
     --tensor-parallel-size "${TP}" --mm-processor-cache-gb 0)
[[ -n "${MAX_LEN}" ]] && CMD+=(--max-model-len "${MAX_LEN}")
CMD+=("${EXTRA[@]}")
# shellcheck disable=SC2206
[[ -n "${VLLM_EXTRA_ARGS:-}" ]] && CMD+=(${VLLM_EXTRA_ARGS})

echo "+ ${CMD[*]}" >&2
exec "${CMD[@]}"
