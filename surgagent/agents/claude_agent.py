"""
Anthropic Claude agent.

Uses the ``anthropic`` Python SDK and reuses the existing prompt-based
structured output contracts from :mod:`surgagent.agents.base`.

Configuration keys
------------------
.. code-block:: python

    config = {
        "model": "claude-haiku-4-5-20251001",
        "api_key": None,            # or ANTHROPIC_API_KEY env var
        "base_url": None,           # optional custom Anthropic-compatible endpoint
        "temperature": 0.0,
        "max_tokens": 1024,
        "n_retries": 3,
        "vision": True,
        "prompt_caching": False,    # optional automatic prompt caching
        "system_prompt": "...",
    }
"""

from __future__ import annotations

import json
import re
from typing import Any

from surgagent.agents.base import BaseAgent
from surgagent.agents.openai_agent import OpenAIAgent
from surgagent.agents.structured_output.anthropic import AnthropicDirectAnswerContract, AnthropicStructuredContract
from surgagent.agents.structured_output.base import LLMResponse, StructuredOutputContract


class ClaudeAgent(BaseAgent):
    """Agent backed by Anthropic's Messages API."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        contract: StructuredOutputContract | None = None,
    ) -> None:
        cfg = dict(config or {})
        cfg.setdefault("max_frames", 16)
        OpenAIAgent._validate_max_frames(cfg.get("max_frames"))
        super().__init__(cfg, contract)
        self._client = self._build_client()

    def _default_contract(self) -> StructuredOutputContract:
        if self.config.get("no_tool"):
            return AnthropicDirectAnswerContract()
        return AnthropicStructuredContract()

    def _build_client(self):
        try:
            import anthropic  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "anthropic package is required for ClaudeAgent. "
                "Install it with: pip install anthropic"
            ) from exc

        kwargs: dict[str, Any] = {}
        api_key = self.config.get("api_key")
        base_url = self.config.get("base_url")
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        return anthropic.Anthropic(**kwargs)

    def _call_llm(
        self,
        messages: list[dict[str, Any]],
        **extra_kwargs: Any,
    ) -> tuple[LLMResponse, dict[str, int]]:
        system_prompt, claude_messages = self._split_system_and_convert_messages(messages)
        response = self._client.messages.create(
            model=self.config.get("model", "claude-haiku-4-5-20251001"),
            system=system_prompt,
            messages=claude_messages,
            temperature=self.config.get("temperature", 0.0),
            max_tokens=self.config.get("max_tokens", 1024),
            **self._prompt_cache_request_kwargs(),
            **extra_kwargs,
        )

        usage = self._usage(response)
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]

        return LLMResponse(
            content=self._response_content(response),
            tool_calls=self._response_tool_calls(response),
            raw=response,
        ), usage

    def _prompt_cache_request_kwargs(self) -> dict[str, Any]:
        """Map shared prompt caching config to Anthropic automatic caching."""
        if isinstance(self.config.get("cache_control"), dict):
            return {"cache_control": dict(self.config["cache_control"])}

        options = self._prompt_caching_options()
        if not options:
            return {}

        cache_control: dict[str, Any] = {
            "type": options.get("type", "ephemeral"),
        }
        ttl = options.get("ttl")
        if ttl is not None:
            cache_control["ttl"] = ttl
        return {"cache_control": cache_control}

    @staticmethod
    def _usage(response: Any) -> dict[str, int]:
        usage_obj = getattr(response, "usage", None)
        usage = {
            "prompt_tokens": getattr(usage_obj, "input_tokens", 0) or 0,
            "completion_tokens": getattr(usage_obj, "output_tokens", 0) or 0,
        }
        for field in ("cache_creation_input_tokens", "cache_read_input_tokens"):
            value = getattr(usage_obj, field, None)
            if value is not None:
                usage[field] = int(value or 0)
        return usage

    def _split_system_and_convert_messages(
        self,
        messages: list[dict[str, Any]],
    ) -> tuple[str | list[dict[str, str]], list[dict[str, Any]]]:
        system_blocks: list[dict[str, str]] = []
        converted: list[dict[str, Any]] = []

        for message in messages:
            role = message.get("role", "user")
            content = message.get("content")
            if role == "system":
                system_blocks.extend(self._claude_system_blocks(content))
                continue
            converted.append({
                "role": role,
                "content": self._claude_content_blocks(content),
            })

        if not system_blocks:
            return "", converted
        return system_blocks, converted

    @staticmethod
    def _claude_system_blocks(content: Any) -> list[dict[str, str]]:
        if isinstance(content, str):
            text = content.strip()
            return [{"type": "text", "text": text}] if text else []

        blocks: list[dict[str, str]] = []
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") != "text":
                    continue
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    blocks.append({"type": "text", "text": text})
        return blocks

    def _claude_content_blocks(self, content: Any) -> list[dict[str, Any]]:
        if isinstance(content, str):
            return [{"type": "text", "text": content}]

        blocks: list[dict[str, Any]] = []
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if block_type == "text":
                    text = block.get("text")
                    if isinstance(text, str):
                        blocks.append({"type": "text", "text": text})
                elif block_type == "image_url":
                    image_block = self._claude_image_block(block.get("image_url"))
                    if image_block is not None:
                        blocks.append(image_block)
        return blocks

    def _claude_image_block(self, image_url: Any) -> dict[str, Any] | None:
        url = image_url.get("url") if isinstance(image_url, dict) else image_url
        if not isinstance(url, str) or not url:
            return None

        data_match = re.match(r"^data:(image/[^;]+);base64,(.+)$", url, flags=re.DOTALL)
        if data_match:
            media_type, data = data_match.groups()
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": data,
                },
            }

        if url.startswith(("http://", "https://")):
            return {
                "type": "image",
                "source": {
                    "type": "url",
                    "url": url,
                },
            }
        return None

    @staticmethod
    def _response_text(response: Any) -> str:
        chunks: list[str] = []
        for block in getattr(response, "content", []) or []:
            if getattr(block, "type", None) != "text":
                continue
            text = getattr(block, "text", None)
            if isinstance(text, str):
                chunks.append(text)
        return "\n".join(chunk for chunk in chunks if chunk)

    @classmethod
    def _response_content(cls, response: Any) -> str:
        tool_calls = cls._response_tool_calls(response)
        if tool_calls:
            payload = tool_calls[0].get("input")
            if isinstance(payload, dict):
                return json.dumps(payload, ensure_ascii=True)
        return cls._response_text(response)

    @staticmethod
    def _response_tool_calls(response: Any) -> list[dict[str, Any]] | None:
        tool_calls: list[dict[str, Any]] = []
        for block in getattr(response, "content", []) or []:
            if getattr(block, "type", None) != "tool_use":
                continue
            tool_calls.append({
                "id": getattr(block, "id", None),
                "name": getattr(block, "name", None),
                "input": getattr(block, "input", None),
                "type": "tool_use",
            })
        return tool_calls or None

    def _obs_to_messages(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Reuse the existing OpenAI-style multimodal conversation format."""
        return OpenAIAgent._obs_to_messages(self, obs)

    def _vision_enabled(self) -> bool:
        return OpenAIAgent._vision_enabled(self)

    def _obs_to_image_urls(self, obs: dict[str, Any]) -> list[str]:
        return OpenAIAgent._obs_to_image_urls(self, obs)

    def _downsample_media_for_prompt(self, media: Any) -> Any:
        return OpenAIAgent._downsample_media_for_prompt(self, media)

    def _media_item_to_image_url(self, item: Any) -> str | None:
        return OpenAIAgent._media_item_to_image_url(self, item)

    @staticmethod
    def _video_frame_to_data_url(frame: Any) -> str | None:
        return OpenAIAgent._video_frame_to_data_url(frame)

    @staticmethod
    def _inline_image_to_data_url(data: Any, mime_type: Any = None) -> str | None:
        return OpenAIAgent._inline_image_to_data_url(data, mime_type)

    @staticmethod
    def _image_source_to_url(source: Any) -> str | None:
        return OpenAIAgent._image_source_to_url(source)
