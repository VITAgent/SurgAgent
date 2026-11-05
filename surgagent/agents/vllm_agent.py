"""
vLLM online-serving agent.

Uses the OpenAI-compatible REST API exposed by vLLM's ``--api-server``
mode.  Point ``base_url`` at your vLLM server and set ``model`` to the
loaded model name.

Start a vLLM server::

    python -m vllm.entrypoints.openai.api_server \
        --model meta-llama/Meta-Llama-3-8B-Instruct \
        --port 8000

Then configure the agent::

    config = {
        "model": "meta-llama/Meta-Llama-3-8B-Instruct",
        "base_url": "http://localhost:8000/v1",
        "api_key": "EMPTY",   # vLLM accepts any non-empty key
        "temperature": 0.0,
        "max_tokens": 1024,
    }

Configuration keys
------------------
Same as :class:`~surgagent.agents.openai_agent.OpenAIAgent`; ``api_version``
is not used.
"""

from __future__ import annotations

from typing import Any

from surgagent.agents.openai_agent import OpenAIAgent
from surgagent.agents.structured_output.base import StructuredOutputContract
from surgagent.agents.structured_output.text import DirectAnswerContract
from surgagent.agents.structured_output.vllm import VLLMDirectAnswerContract, VLLMGuidedContract


class VLLMAgent(OpenAIAgent):
    """Agent backed by a vLLM online-serving endpoint.

    This is a thin wrapper around :class:`~surgagent.agents.openai_agent.OpenAIAgent`
    that sets sensible defaults for vLLM deployments.
    """

    _DEFAULT_BASE_URL = "http://localhost:8000/v1" # set base_url to your vLLM server's OpenAPI endpoint
    _DEFAULT_API_KEY = "EMPTY"
    _PROMPT_ONLY_DIRECT_ANSWER_MODELS = {
        "FreedomIntelligence/HuatuoGPT-Vision-34B-hf",
        "mistralai/Pixtral-12B-2409",
    }

    def __init__( # use VLLMGuidedContract by default for token-level constrained decoding
        self,
        config: dict[str, Any] | None = None,
        contract: StructuredOutputContract | None = None,
    ) -> None:
        cfg = dict(config or {})
        cfg.setdefault("base_url", self._DEFAULT_BASE_URL)
        cfg.setdefault("api_key", self._DEFAULT_API_KEY)
        if contract is None:
            # vLLM's main value here is token-level constrained decoding via
            # ``guided_json``, so use it by default for both tool-calling and
            # no-tool runs.
            if cfg.get("no_tool"):
                if cfg.get("model") in self._PROMPT_ONLY_DIRECT_ANSWER_MODELS:
                    if int(cfg.get("n_retries", 1) or 1) < 2:
                        cfg["n_retries"] = 2
                    contract = DirectAnswerContract()
                else:
                    contract = VLLMDirectAnswerContract(
                        backend=cfg.get("guided_decoding_backend"),
                    )
            else:
                contract = VLLMGuidedContract(
                    backend=cfg.get("guided_decoding_backend"),
                )
        super().__init__(cfg, contract=contract)
