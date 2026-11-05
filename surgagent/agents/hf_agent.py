"""
HuggingFace Transformers agent (local inference).

Loads a model from the HuggingFace Hub (or a local path) using the
``transformers`` library and runs inference directly on the machine.

This agent is suitable for:
* Offline / air-gapped environments.
* Research experiments with fine-tuned models.
* Avoiding API costs during development.

Performance note
----------------
Local inference is significantly slower than API-based agents.  Use
quantised models (``load_in_4bit=True``) or batch the dataset with the
:class:`~surgagent.runners.batch.BatchRunner` for reasonable throughput.

Configuration keys
------------------
.. code-block:: python

    config = {
        "model": "meta-llama/Meta-Llama-3-8B-Instruct",  # HF model id or path
        "device": "cuda",          # "cpu", "cuda", "mps"
        "torch_dtype": "auto",     # "auto", "float16", "bfloat16"
        "load_in_4bit": False,     # BitsAndBytes 4-bit quantisation
        "load_in_8bit": False,     # BitsAndBytes 8-bit quantisation
        "max_new_tokens": 512,
        "temperature": 0.0,
        "do_sample": False,
        "n_retries": 3,
        "system_prompt": "...",
    }
"""

from __future__ import annotations

from typing import Any

from surgagent.agents.base import BaseAgent
from surgagent.agents.structured_output.base import LLMResponse, StructuredOutputContract


class HFAgent(BaseAgent):
    """Agent backed by a locally-loaded HuggingFace model.

    The model and tokeniser are loaded lazily on first :meth:`act` call (or
    explicitly via :meth:`load`).

    Parameters
    ----------
    config : dict
        See module docstring for supported keys.
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        contract: StructuredOutputContract | None = None,
    ) -> None:
        super().__init__(config, contract)
        self._pipeline = None

    def load(self) -> None:
        """Load the model into memory (called automatically on first use)."""
        try:
            import torch  # noqa: PLC0415
            from transformers import pipeline  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "transformers and torch are required for HFAgent. "
                "Install them with: pip install transformers torch"
            ) from exc

        model_id = self.config.get("model")
        if not model_id:
            raise ValueError("HFAgent config must include 'model'.")

        kwargs: dict[str, Any] = {
            "task": "text-generation",
            "model": model_id,
            "device_map": self.config.get("device", "auto"),
        }

        dtype_str = self.config.get("torch_dtype", "auto")
        if dtype_str != "auto":
            kwargs["torch_dtype"] = getattr(torch, dtype_str)

        if self.config.get("load_in_4bit"):
            from transformers import BitsAndBytesConfig  # noqa: PLC0415
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        elif self.config.get("load_in_8bit"):
            from transformers import BitsAndBytesConfig  # noqa: PLC0415
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

        self._pipeline = pipeline(**kwargs)

    def _call_llm(
        self,
        messages: list[dict[str, Any]],
        **_: Any,
    ) -> tuple[LLMResponse, dict[str, int]]:
        if self._pipeline is None:
            self.load()

        # HF pipeline does not support structured output extra_kwargs — ignored.
        outputs = self._pipeline(
            messages,
            max_new_tokens=self.config.get("max_new_tokens", 512),
            temperature=self.config.get("temperature", 0.0),
            do_sample=self.config.get("do_sample", False),
            return_full_text=False,
        )

        # transformers pipeline returns a list of dicts
        raw: str = outputs[0]["generated_text"]

        # HF pipelines don't report token usage; approximate from text length
        usage = {
            "prompt_tokens": sum(
                len(m["content"].split()) for m in messages
                if isinstance(m.get("content"), str)
            ),
            "completion_tokens": len(raw.split()),
            "total_tokens": 0,
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]

        return LLMResponse(content=raw), usage
