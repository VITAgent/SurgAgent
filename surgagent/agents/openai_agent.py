"""
OpenAI-compatible agent.

Uses the ``openai`` Python SDK, which means it works with:

* OpenAI API (gpt-4o, gpt-4-turbo, …)
* Azure OpenAI Service
* Any OpenAI-compatible endpoint (Ollama, LiteLLM proxy, …)

Configuration keys
------------------
.. code-block:: python

    config = {
        "model": "gpt-4o",           # required
        "api_key": "sk-...",         # or OPENAI_API_KEY env var
        "base_url": None,            # set for Azure / custom endpoints
        "api_version": None,         # Azure only
        "temperature": 0.0,
        "max_tokens": 1024,
        "n_retries": 3,
        "api_mode": "auto",        # prefer responses, then fall back to chat
        "no_tool": False,          # direct-answer mode for no-tool envs
        "prompt_caching": False,   # optional; OpenAI caches automatically
        "system_prompt": "...",      # override default
    }
"""

from __future__ import annotations

import base64
import math
import mimetypes
import re
from pathlib import Path
from typing import Any

from surgagent.agents.base import BaseAgent
from surgagent.agents.structured_output.base import LLMResponse, StructuredOutputContract
from surgagent.agents.structured_output.openai import OpenAIDirectAnswerContract, OpenAIStructuredContract


class OpenAIAgent(BaseAgent):
    """Agent backed by OpenAI's modern response APIs.

    Parameters
    ----------
    config : dict
        See module docstring for supported keys.
    contract : StructuredOutputContract | None
        Controls system prompt format, API request kwargs, and response
        parsing. Defaults to the OpenAI-native structured output path in
        tool-calling mode, or ``DirectAnswerContract`` when
        ``config["no_tool"]`` is set. Pass a custom contract to override
        this backend default explicitly.

    Notes
    -----
    This backend prefers the newer ``/responses`` carrier when possible, but
    retains a ``chat.completions`` fallback for compatibility with endpoints
    that do not implement the newer API shape.
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        contract: StructuredOutputContract | None = None,
    ) -> None:
        cfg = dict(config or {})
        cfg.setdefault("max_frames", self._default_max_frames_for_model(cfg.get("model")))
        self._validate_max_frames(cfg.get("max_frames"))
        super().__init__(cfg, contract)
        self._client = self._build_client()

    def _default_contract(self) -> StructuredOutputContract:
        """Prefer OpenAI-native structured output for tool-calling runs.

        We intentionally default OpenAI tool-calling to ``response_format``
        schema constraints instead of the prompt-only JSON contract. This
        keeps the action space tightly constrained without requiring callers
        to opt into a separate config path.
        """
        if self.config.get("no_tool"):
            return OpenAIDirectAnswerContract()
        return OpenAIStructuredContract()

    def _build_client(self):
        try:
            import openai  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "openai package is required for OpenAIAgent. "
                "Install it with: pip install openai"
            ) from exc

        api_key = self.config.get("api_key")
        base_url = self.config.get("base_url")
        api_version = self.config.get("api_version")

        if api_version:
            # Azure OpenAI
            return openai.AzureOpenAI(
                api_key=api_key,
                azure_endpoint=base_url,
                api_version=api_version,
            )
        return openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
        )

    def _call_llm(
        self,
        messages: list[dict[str, Any]],
        **extra_kwargs: Any,
    ) -> tuple[LLMResponse, dict[str, int]]:
        # Default to the compatibility mode: prefer the newer Responses API,
        # but automatically fall back to chat completions when an endpoint
        # does not fully support the response-native request shape yet.
        api_mode = self.config.get("api_mode", "auto")

        if self._should_use_responses(api_mode, extra_kwargs):
            try:
                # Prefer the newer Responses carrier when the contract does not
                # require chat-specific kwargs.
                return self._call_llm_via_responses(messages, **extra_kwargs)
            except Exception:
                # ``auto`` means "prefer responses, but gracefully fall back to
                # chat completions when the backend does not support it".
                if api_mode != "auto":
                    raise

        return self._call_llm_via_chat(messages, **extra_kwargs)

    def _should_use_responses(self, api_mode: str, extra_kwargs: dict[str, Any]) -> bool:
        """Choose the OpenAI carrier for this request.

        ``/responses`` is the preferred OpenAI-native path, but some contracts
        still rely on chat-specific kwargs such as ``response_format``.
        Those should continue to use ``chat.completions`` until the contract is
        migrated to a response-native shape.

        In particular, the default OpenAI tool-calling path uses
        ``OpenAIStructuredContract``, which supplies ``response_format``.
        That means structured tool calls deliberately stay on
        ``chat.completions`` for now, while text-only or no-tool requests can
        still take the ``/responses`` path when compatible.
        """
        if api_mode not in {"responses", "chat", "auto"}:
            raise ValueError(
                f"Unsupported OpenAIAgent api_mode {api_mode!r}. "
                "Expected one of: 'responses', 'chat', 'auto'."
            )
        if api_mode == "chat":
            return False
        # ``tools`` stays on chat.completions too: the Responses carrier uses a
        # different (flat) tool-definition shape and its input mapper cannot
        # represent assistant tool_calls or tool-result messages.
        if any(key in extra_kwargs for key in ("response_format", "extra_body", "tools")):
            return False
        return True

    def _call_llm_via_chat(
        self,
        messages: list[dict[str, Any]],
        **extra_kwargs: Any,
    ) -> tuple[LLMResponse, dict[str, int]]:
        optional_kwargs: dict[str, Any] = {}
        seed = self.config.get("seed")
        if seed is not None:
            # Request-level seed so multi-seed consistency runs are reproducible
            # and provably distinct across seeds (vLLM/OpenAI both accept it).
            optional_kwargs["seed"] = seed
        if self.config.get("capture_logprobs"):
            optional_kwargs["logprobs"] = True
            optional_kwargs["top_logprobs"] = int(self.config.get("top_logprobs", 20))
        # Frequency penalty breaks degenerate whitespace/token loops (e.g. a
        # Thinking model stalling on whitespace inside the guided-JSON reasoning
        # field until max_tokens, which truncates the JSON and fails parsing).
        fp = self.config.get("frequency_penalty")
        if fp is not None:
            optional_kwargs["frequency_penalty"] = float(fp)
        response = self._client.chat.completions.create(
            model=self.config.get("model", "gpt-4o"),
            messages=messages,
            temperature=self.config.get("temperature", 0.0),
            max_tokens=self.config.get("max_tokens", 1024),
            **self._prompt_cache_request_kwargs(),
            **optional_kwargs,
            **extra_kwargs,
        )
        msg = response.choices[0].message
        usage = self._chat_usage(response)
        return LLMResponse(
            content=msg.content,
            tool_calls=self._serialize_tool_calls(msg.tool_calls),
            # vLLM extension: populated when the server runs a reasoning parser
            # (e.g. --reasoning-parser qwen3, which moves a Qwen <think> block
            # out of the content). Absent on stock OpenAI.
            reasoning_content=getattr(msg, "reasoning_content", None),
            # "length" here means the budget cut the output off before the tool
            # call could be emitted — indistinguishable from a refusal without
            # this field.
            finish_reason=getattr(response.choices[0], "finish_reason", None),
            logprobs=self._extract_chat_logprobs(response),
            raw=response,
        ), usage

    @staticmethod
    def _serialize_tool_calls(tool_calls: Any) -> list[dict[str, Any]] | None:
        """Normalise SDK tool-call objects to plain dicts.

        The conversation history holding these entries must survive deepcopy
        and JSON serialization (raw_request logging, batch-loop episode state),
        so pydantic models are dumped up front.
        """
        if not tool_calls:
            return None
        serialized: list[dict[str, Any]] = []
        for call in tool_calls:
            if isinstance(call, dict):
                serialized.append(call)
            elif hasattr(call, "model_dump"):
                serialized.append(call.model_dump())
            else:
                function = getattr(call, "function", None)
                serialized.append({
                    "id": getattr(call, "id", None),
                    "type": getattr(call, "type", "function"),
                    "function": {
                        "name": getattr(function, "name", None),
                        "arguments": getattr(function, "arguments", None),
                    },
                })
        return serialized

    @staticmethod
    def _extract_chat_logprobs(response: Any) -> list[dict[str, Any]] | None:
        """Per-token chat logprobs → tau2-uq-artifacts shape, or ``None``.

        Each token row carries the chosen logprob/prob plus the top-k candidate
        tokens/logprobs, the entropy of the (renormalized) top-k distribution,
        and the cumulative top-k probability mass — mirroring the field names in
        ``changdae/tau2-uq-artifacts`` so artifacts are directly comparable.
        """
        try:
            content = response.choices[0].logprobs.content
        except (AttributeError, IndexError, TypeError):
            return None
        if not content:
            return None
        out: list[dict[str, Any]] = []
        for idx, tok in enumerate(content):
            top = getattr(tok, "top_logprobs", None) or []
            topk_tokens = [getattr(a, "token", None) for a in top]
            topk_logprobs = [getattr(a, "logprob", None) for a in top]
            valid = [lp for lp in topk_logprobs if lp is not None]
            topk_entropy = None
            topk_mass = None
            if valid:
                probs = [math.exp(lp) for lp in valid]
                topk_mass = float(sum(probs))
                norm = topk_mass or 1.0
                topk_entropy = float(
                    -sum((p / norm) * math.log(p / norm) for p in probs if p > 0)
                )
            chosen_lp = getattr(tok, "logprob", None)
            out.append({
                "token_idx": idx,
                "token": getattr(tok, "token", None),
                "chosen_logprob": chosen_lp,
                "chosen_prob": (math.exp(chosen_lp) if chosen_lp is not None else None),
                "topk_tokens": topk_tokens,
                "topk_logprobs": topk_logprobs,
                "topk_entropy": topk_entropy,
                "topk_mass": topk_mass,
            })
        return out

    def _call_llm_via_responses(
        self,
        messages: list[dict[str, Any]],
        **extra_kwargs: Any,
    ) -> tuple[LLMResponse, dict[str, int]]:
        request = {
            "model": self.config.get("model", "gpt-4o"),
            "input": self._messages_to_response_input(messages),
            "temperature": self.config.get("temperature", 0.0),
            "max_output_tokens": self.config.get("max_tokens", 1024),
            **self._prompt_cache_request_kwargs(),
            **self._responses_kwargs(extra_kwargs),
        }

        response = self._client.responses.create(**request)
        usage = self._responses_usage(response)

        return LLMResponse(
            content=self._responses_output_text(response),
            tool_calls=self._responses_tool_calls(response),
            finish_reason=self._responses_finish_reason(response),
            raw=response,
        ), usage

    @staticmethod
    def _responses_finish_reason(response: Any) -> str | None:
        """Map the Responses API's incomplete status to a chat finish_reason.

        Responses reports a budget cut-off as
        ``status="incomplete"`` + ``incomplete_details.reason="max_output_tokens"``
        rather than chat's ``finish_reason="length"``. Normalise to the chat
        spelling so contracts only ever check one value.
        """
        if getattr(response, "status", None) != "incomplete":
            return "stop" if getattr(response, "status", None) == "completed" else None
        details = getattr(response, "incomplete_details", None)
        reason = getattr(details, "reason", None) if details is not None else None
        return "length" if reason == "max_output_tokens" else None

    def _responses_kwargs(self, extra_kwargs: dict[str, Any]) -> dict[str, Any]:
        """Translate carrier-neutral kwargs into the Responses API shape."""
        translated = dict(extra_kwargs)

        if "messages" in translated:
            translated.pop("messages")

        # ``text.format`` is the response-native equivalent of "give me text
        # output". More specialized structured-output contracts continue to use
        # the chat fallback until we teach them a response-native schema path.
        # This is why the OpenAI structured tool-calling default does not hit
        # ``/responses`` today even when ``api_mode="auto"``.
        translated.setdefault("text", {"format": {"type": "text"}})

        if reasoning := self.config.get("reasoning"):
            translated["reasoning"] = reasoning

        return translated

    def _prompt_cache_request_kwargs(self) -> dict[str, Any]:
        """Expose OpenAI prompt caching knobs when configured.

        OpenAI prompt caching works automatically for eligible prompts, so this
        method only forwards optional routing and retention hints.
        """
        options = self._prompt_caching_options()
        cache_key = options.get("key", self.config.get("prompt_cache_key"))
        retention = options.get("retention", self.config.get("prompt_cache_retention"))

        kwargs: dict[str, Any] = {}
        if isinstance(cache_key, str) and cache_key.strip():
            kwargs["prompt_cache_key"] = cache_key.strip()
        if retention is not None:
            if retention not in {"in_memory", "24h"}:
                raise ValueError(
                    "Unsupported OpenAI prompt cache retention. "
                    "Expected 'in_memory' or '24h'."
                )
            kwargs["prompt_cache_retention"] = retention
        return kwargs

    @staticmethod
    def _cached_tokens(details: Any) -> int | None:
        if details is None:
            return None
        if isinstance(details, dict):
            value = details.get("cached_tokens")
        else:
            value = getattr(details, "cached_tokens", None)
        if value is None:
            return None
        return int(value or 0)

    @classmethod
    def _chat_usage(cls, response: Any) -> dict[str, int]:
        usage_obj = getattr(response, "usage", None)
        usage = {
            "prompt_tokens": getattr(usage_obj, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage_obj, "completion_tokens", 0) or 0,
            "total_tokens": getattr(usage_obj, "total_tokens", 0) or 0,
        }
        cached_tokens = cls._cached_tokens(getattr(usage_obj, "prompt_tokens_details", None))
        if cached_tokens is not None:
            usage["cached_prompt_tokens"] = cached_tokens
        return usage

    @classmethod
    def _responses_usage(cls, response: Any) -> dict[str, int]:
        usage_obj = getattr(response, "usage", None)
        usage = {
            "prompt_tokens": getattr(usage_obj, "input_tokens", 0) or 0,
            "completion_tokens": getattr(usage_obj, "output_tokens", 0) or 0,
            "total_tokens": getattr(usage_obj, "total_tokens", 0) or 0,
        }
        cached_tokens = cls._cached_tokens(getattr(usage_obj, "input_tokens_details", None))
        if cached_tokens is not None:
            usage["cached_prompt_tokens"] = cached_tokens
        return usage

    def _messages_to_response_input(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Map chat-style conversation messages to the Responses API input shape."""
        items: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role", "user")
            if role == "system":
                # Keep system/developer guidance in-band so the responses path
                # behaves like the existing chat-based agent from the model's
                # point of view.
                role = "developer"

            items.append({
                "role": role,
                "content": self._response_input_content(message.get("content")),
            })
        return items

    def _response_input_content(self, content: Any) -> list[dict[str, Any]]:
        """Convert one chat content payload into Responses API input items."""
        if isinstance(content, str):
            return [{"type": "input_text", "text": content}]

        items: list[dict[str, Any]] = []
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if block_type == "text":
                    text = block.get("text")
                    if isinstance(text, str):
                        items.append({"type": "input_text", "text": text})
                elif block_type == "image_url":
                    image_url = block.get("image_url")
                    if isinstance(image_url, dict):
                        url = image_url.get("url")
                    else:
                        url = image_url
                    if isinstance(url, str):
                        items.append({"type": "input_image", "image_url": url})
        return items

    @staticmethod
    def _responses_output_text(response: Any) -> str:
        """Extract the normalized text payload from a Responses API result."""
        output_text = getattr(response, "output_text", None)
        if isinstance(output_text, str):
            return output_text

        chunks: list[str] = []
        for item in getattr(response, "output", []) or []:
            if getattr(item, "type", None) != "message":
                continue
            for content in getattr(item, "content", []) or []:
                if getattr(content, "type", None) == "output_text":
                    text = getattr(content, "text", None)
                    if isinstance(text, str):
                        chunks.append(text)
        return "\n".join(chunk for chunk in chunks if chunk)

    @staticmethod
    def _responses_tool_calls(response: Any) -> list[Any] | None:
        """Collect function/tool-call items from a Responses API result."""
        # Keep tool-call items separate at the carrier layer. The normalized
        # step wrapper above this layer can decide how to pair them with any
        # rationale or text emitted in the same model interaction.
        calls = [
            item
            for item in (getattr(response, "output", []) or [])
            if getattr(item, "type", None) in {"function_call", "tool_call"}
        ]
        return calls or None

    def _obs_to_messages(self, obs: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
        """Encode observations as text or text+image blocks for vision models.

        With a native tool-calling contract, the tool output is emitted as a
        preceding protocol message (paired to the pending call id) and only the
        task-tracking scaffold stays in the user text. Images always ride on the
        user message: the chat tool-result message is text-only.
        """
        prefix, include_result = self._native_result_prefix(obs)
        # if vision is disabled，obs is converted to text-only content, even if it contains images.
        text = self._obs_to_text(obs, include_tool_result=include_result)

        # if there are images and vision is enabled, include them as image_url blocks in the content.
        user: dict[str, Any]
        image_urls = self._obs_to_image_urls(obs) if self._vision_enabled() else []
        if not image_urls:
            user = {"role": "user", "content": text}
        else:
            content: list[dict[str, Any]] = [{"type": "text", "text": text}]
            content.extend(
                {"type": "image_url", "image_url": {"url": image_url}}
                for image_url in image_urls
            )
            user = {"role": "user", "content": content}
        if prefix:
            return [*prefix, user]
        return user

    def _vision_enabled(self) -> bool:
        """Whether multimodal payloads should be sent for this agent."""
        # Default to vision-on so image-bearing observations keep working
        # without extra config, but allow per-agent opt-out for text-only models.
        return bool(self.config.get("vision", True))

    def _obs_to_image_urls(self, obs: dict[str, Any]) -> list[str]:
        """Collect image payloads from the observation and normalise to URLs."""
        image_urls: list[str] = []

        def add(url: str | None) -> None:
            # Dedupe across turns: the task-level frame is re-injected into
            # every obs (see ``envs/surgagentgym/env.py:_augment_obs``) and
            # perceive overlays accumulate, so without this check the same
            # base64 payload would be sent again on each step. ``reset()``
            # clears ``_sent_image_urls`` between episodes.
            if not url or url in self._sent_image_urls:
                return
            self._sent_image_urls.add(url)
            image_urls.append(url)

        media = self._downsample_media_for_prompt(obs.get("media"))
        if isinstance(media, list):
            for item in media:
                add(self._media_item_to_image_url(item))

        video_frames = obs.get("video_frames")
        if isinstance(video_frames, list):
            for frame in video_frames:
                add(self._video_frame_to_data_url(frame))

        context = obs.get("context")
        if isinstance(context, dict):
            for key in ("frame_path", "image_path", "image_url"):
                add(self._image_source_to_url(context.get(key)))
            context_images = context.get("images")
            if isinstance(context_images, list):
                for image in context_images:
                    add(self._image_source_to_url(image))

        for key in ("image", "image_path", "image_url"):
            add(self._image_source_to_url(obs.get(key)))

        images = obs.get("images")
        if isinstance(images, list):
            for image in images:
                add(self._image_source_to_url(image))

        return image_urls

    def _downsample_media_for_prompt(self, media: Any) -> Any:
        """Uniformly cap multi-frame prompt media while preserving endpoints.

        The index arithmetic here is load-bearing beyond this method:
        ``SurgAgentGymEnv._resolve_image_path`` inverts it with the identical
        formula to turn a ``perceive(frame=k)`` index back into a source frame,
        and ``run_batch`` propagates ``max_frames`` into the env so the tool
        advertises ``frame`` over the same range the model was shown. Changing
        the sampling here without changing that mapping would silently point
        perceive at different frames than the ones in the prompt.
        """
        max_frames = self.config.get("max_frames")
        if max_frames is None or not isinstance(media, list) or len(media) <= max_frames:
            return media
        if max_frames < 2:
            return media[:1]

        last_index = len(media) - 1
        indices = {
            round(position * last_index / (max_frames - 1))
            for position in range(max_frames)
        }
        return [media[idx] for idx in sorted(indices)]

    @staticmethod
    def _validate_max_frames(max_frames: Any) -> None:
        if max_frames is None:
            return
        if not isinstance(max_frames, int) or max_frames < 2:
            raise ValueError(
                f"Unsupported max_frames {max_frames!r}. Expected None or an integer >= 2."
            )

    @staticmethod
    def _default_max_frames_for_model(model: Any) -> int:
        """Choose a conservative default frame cap based on apparent model size."""
        size_b = OpenAIAgent._parse_model_size_billions(model)
        if size_b is not None and size_b >= 24:
            return 16
        return 8

    @staticmethod
    def _parse_model_size_billions(model: Any) -> float | None:
        if not isinstance(model, str):
            return None
        match = re.search(r"(\d+(?:\.\d+)?)\s*b\b", model.lower())
        if match is None:
            return None
        try:
            return float(match.group(1))
        except ValueError:
            return None

    def _media_item_to_image_url(self, item: Any) -> str | None:
        """Extract an image payload from one canonical media descriptor."""
        if not isinstance(item, dict):
            return None

        kind = item.get("kind")
        if kind not in (None, "image"):
            return None
        mime_type = item.get("mime_type")
        if isinstance(mime_type, str) and mime_type and not mime_type.startswith("image/"):
            return None

        url = item.get("url")
        if isinstance(url, str) and url:
            return self._image_source_to_url(url)

        path = item.get("path")
        if isinstance(path, str) and path:
            return self._image_source_to_url(path)

        data = item.get("data")
        if data in (None, ""):
            return None
        return self._inline_image_to_data_url(data, item.get("mime_type"))

    @staticmethod
    def _video_frame_to_data_url(frame: Any) -> str | None:
        """Normalise a base64 frame string into an OpenAI-ready data URL."""
        if frame is None:
            return None
        return OpenAIAgent._inline_image_to_data_url(frame, "image/jpeg")

    @staticmethod
    def _inline_image_to_data_url(data: Any, mime_type: Any = None) -> str | None:
        """Normalise inline image bytes/base64 to an OpenAI-ready data URL."""
        resolved_mime_type = mime_type if isinstance(mime_type, str) and mime_type else "image/jpeg"

        if isinstance(data, bytes):
            encoded = base64.b64encode(data).decode("ascii")
            return f"data:{resolved_mime_type};base64,{encoded}"
        if not isinstance(data, str):
            return None

        data = data.strip()
        if not data:
            return None
        if data.startswith(("data:image/", "http://", "https://")):
            return data
        return f"data:{resolved_mime_type};base64,{data}"

    @staticmethod
    def _image_source_to_url(source: Any) -> str | None:
        """Normalise an image path, URL, or bytes payload into a usable URL."""
        if source is None:
            return None
        if isinstance(source, bytes):
            encoded = base64.b64encode(source).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
        if not isinstance(source, str):
            return None

        source = source.strip()
        if not source:
            return None
        if source.startswith(("data:image/", "http://", "https://")):
            return source

        path = Path(source).expanduser()
        if not path.is_file():
            return None

        mime_type, _ = mimetypes.guess_type(path.name)
        if mime_type and not mime_type.startswith("image/"):
            return None
        if not mime_type:
            mime_type = "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"
