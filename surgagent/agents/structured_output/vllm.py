"""
VLLMGuidedContract — token-level constrained decoding via guided_json.

Passes a JSON schema to vLLM's ``guided_json`` parameter (via ``extra_body``),
which enforces the output at the token level using a constrained decoding
backend (outlines, lm-format-enforcer, or xgrammar).

No fine-tuning required — works with any model served by vLLM regardless
of whether it was instruction-tuned for tool calling.

Compatible with: vLLM >= 0.4.0 (online serving via OpenAI-compatible API).

Configuration (on the vLLM server side)
----------------------------------------
The guided decoding backend is selected server-side.  To override from the
client, pass ``guided_decoding_backend`` inside ``extra_body``::

    VLLMGuidedContract(backend="xgrammar")

Offline inference
-----------------
For offline (``vllm.LLM``) use, pass ``GuidedDecodingParams`` directly to
``SamplingParams`` — this parser only targets the online serving path.
"""

from __future__ import annotations

import json
from typing import Any

from surgagent.agents.structured_output.base import (
    LLMResponse,
    StructuredOutputContract,
    extract_step_reasoning,
)
from surgagent.agents.structured_output.text import (
    _BOX_LIST_ANSWER_KIND,
    _DICT_OBJECT_ANSWER_KIND,
    _LABEL_LIST_ANSWER_KIND,
    _RUBRIC_TASK_SPECS,
    _TRIPLET_LIST_ANSWER_KIND,
    DirectAnswerContract,
)
from surgagent.core.schema import ActionCall, ActionParseError, AgentStep, ToolSchema


class VLLMGuidedContract(StructuredOutputContract):
    """vLLM guided JSON decoding via ``extra_body``.

    System prompt: tool descriptions via ``ToolSchema.to_text()``.
    No JSON format instruction needed — constrained decoding guarantees
    structurally valid JSON matching the step wrapper schema (including the
    nested ``action_call`` object).

    Request kwargs: ``extra_body={"guided_json": <schema>}`` passed through
    the OpenAI-compatible client to the vLLM server, where the schema models
    a step wrapper with optional ``reasoning`` plus nested ``action_call``.

    Parse: constrained step JSON plus a step-level wrapper preserving the
    optional ``reasoning`` field outside the narrow ``ActionCall`` object.

    Parameters
    ----------
    backend : str | None
        Guided decoding backend to request (``"outlines"``,
        ``"lm-format-enforcer"``, ``"xgrammar"``).  ``None`` uses the
        server default.
    """

    def __init__(self, backend: str | None = None) -> None:
        super().__init__()
        self._backend = backend

    def system_prompt_suffix(self, tools: list[ToolSchema]) -> str:
        # No ACTION_FORMAT instruction — constrained decoding handles format.
        # Still describe tools so the model understands what each one does.
        if not tools:
            return self.cot_preamble()
        tool_block = "\n".join(s.to_text() for s in tools)
        return f"{self.cot_preamble()}Available tools:\n{tool_block}"

    # token-level constrained decoding via ``guided_json``
    # — pass the schema through ``extra_body``.
    def request_kwargs(self, tools: list[ToolSchema]) -> dict[str, Any]:
        guided: dict[str, Any] = {"guided_json": self._step_schema(tools)}
        if self._backend:
            guided["guided_decoding_backend"] = self._backend
        return {"extra_body": guided}

    def parse(self, response: LLMResponse) -> AgentStep | ActionParseError:
        raw = response.content or ""
        action = ActionCall.parse(self._action_json(raw))
        if isinstance(action, ActionParseError):
            return action
        return AgentStep(
            reasoning=extract_step_reasoning(raw) if self.reasoning_enabled() else None,
            action_call=action,
            raw=raw,
        )

    def _step_schema(self, tools: list[ToolSchema]) -> dict[str, Any]:
        """JSON schema for ``{"reasoning", "action_call"}`` (reasoning first).

        When ``reasoning_mode=on`` the ``reasoning`` field is REQUIRED, not
        merely allowed: xgrammar/vllm_guided won't force an optional field,
        and Qwen3-VL-Instruct tends to skip optional parts to save tokens,
        which makes the switch silently ineffective. ``DirectAnswerContract``
        (``_answer_schema``) uses the same reasoning-first insertion order.

        Key ordering: when reasoning is enabled it MUST appear before
        ``action_call`` in the properties dict. xgrammar respects insertion
        order for object generation, and reasoning-after-action_call leaves a
        post-``action_call`` whitespace gap where the model stalls (emits
        valid JSON whitespace tokens until ``max_tokens`` -- observed on
        both Thinking and Instruct variants under C2/retrieve, with submit
        responses padded out to 63k+ chars). Forcing reasoning first
        eliminates that stall window because the model has to emit
        meaningful content before it can close the JSON.
        """
        properties: dict[str, Any] = {}
        if self.reasoning_enabled():
            # maxLength caps reasoning at 4000 characters (~1140 Qwen tokens),
            # leaving ~900 tokens of the 2048 max_tokens budget for the
            # action_call JSON. This is the second half of the death-loop
            # fix: reasoning-first ordering (above) prevents trailing
            # whitespace stalls after action_call closes; maxLength prevents
            # the reasoning field itself from looping (cholec80-CVS observed
            # ~300-token blocks repeated until max_tokens — model never
            # closes the JSON, prediction = None on all 30 episodes).
            properties["reasoning"] = {
                "type": "string",
                "maxLength": 4000,
                "description": "Brief rationale for the next action.",
            }
            required = ["reasoning", "action_call"]
        else:
            required = ["action_call"]
        properties["action_call"] = self._action_schema(tools)
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    @staticmethod
    def _action_schema(tools: list[ToolSchema]) -> dict[str, Any]:
        """Per-tool discriminated schema so ``params`` is enforced per action.

        Each branch binds ``action: const=<name>`` to the tool's own
        ``to_json_schema()``. SubmitTool's task-aware override flows
        through here so tool mode's ``params.answer`` gets the same
        shape as no-tool's DirectAnswer (issue #100). Single-tool case
        collapses to one concrete branch (no anyOf ambiguity).
        """
        def branch(t: ToolSchema) -> dict[str, Any]:
            return {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "const": t.name},
                    "params": t.to_json_schema(),
                },
                "required": ["action", "params"],
                "additionalProperties": False,
            }
        if len(tools) == 1:
            return branch(tools[0])
        return {"anyOf": [branch(t) for t in tools]}

    @staticmethod
    def _action_json(raw: str) -> str:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            action_call = VLLMGuidedContract._extract_object_after_key(
                raw, "action_call"
            )
            if isinstance(action_call, dict):
                return json.dumps(action_call)
            return raw
        action_call = data.get("action_call")
        if not isinstance(action_call, dict):
            return raw
        return json.dumps(action_call)

    @staticmethod
    def _extract_object_after_key(raw: str, key: str) -> dict[str, Any] | None:
        """Extract a valid object value even if the outer wrapper is malformed."""
        marker = json.dumps(key)
        marker_idx = raw.find(marker)
        if marker_idx < 0:
            return None
        colon_idx = raw.find(":", marker_idx + len(marker))
        if colon_idx < 0:
            return None
        object_idx = raw.find("{", colon_idx + 1)
        if object_idx < 0:
            return None
        try:
            value, _ = json.JSONDecoder().raw_decode(raw[object_idx:])
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None


class VLLMDirectAnswerContract(DirectAnswerContract):
    """vLLM guided JSON decoding for no-tool direct answers."""

    def __init__(self, backend: str | None = None) -> None:
        super().__init__()
        self._backend = backend

    def request_kwargs(self, _tools: list[ToolSchema]) -> dict[str, Any]:
        guided: dict[str, Any] = {"guided_json": self._answer_schema()}
        if self._backend:
            guided["guided_decoding_backend"] = self._backend
        return {"extra_body": guided}

    def _answer_schema(self) -> dict[str, Any]:
        # Key ordering mirrors ``_step_schema``: when reasoning is enabled it MUST
        # be inserted into ``properties`` BEFORE ``answer``. xgrammar respects
        # insertion order for object generation, so answer-before-reasoning makes
        # the reasoning post-hoc (emitted after the answer is already committed)
        # and reopens the same trailing-whitespace stall window. Insert reasoning
        # first so it actually conditions the direct answer.
        properties: dict[str, Any] = {}
        required = ["answer"]
        if self.reasoning_enabled():
            properties["reasoning"] = {
                "type": "string",
                "description": "Brief rationale for the direct answer.",
            }
            required = ["reasoning", "answer"]
        properties["answer"] = self._answer_value_schema()
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    def _answer_value_schema(self) -> dict[str, Any]:
        kind = self._answer_kind()
        if kind == _BOX_LIST_ANSWER_KIND:
            return {
                "type": "array",
                "items": self._box_schema(),
            }
        if kind == _LABEL_LIST_ANSWER_KIND:
            return {
                "type": "array",
                "items": {"type": "string"},
            }
        if kind == _TRIPLET_LIST_ANSWER_KIND:
            # Angle-bracket triplet strings to match cholect50 GT storage shape.
            return {
                "type": "array",
                "items": {"type": "string"},
            }
        if kind == _DICT_OBJECT_ANSWER_KIND:
            return self._rubric_schema()
        return {"type": "string"}

    @staticmethod
    def _box_schema() -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "instrument": {"type": "string"},
                "x1": {"type": "number"},
                "y1": {"type": "number"},
                "w": {"type": "number"},
                "h": {"type": "number"},
            },
            "required": ["instrument", "x1", "y1", "w", "h"],
            "additionalProperties": False,
        }

    @staticmethod
    def _triplet_schema() -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "instrument": {"type": "string"},
                "verb": {"type": "string"},
                "target": {"type": "string"},
            },
            "required": ["instrument", "verb", "target"],
            "additionalProperties": False,
        }

    def _rubric_schema(self) -> dict[str, Any]:
        spec = _RUBRIC_TASK_SPECS.get(self._current_task_name or "")
        if spec is None:
            return {"type": "object", "additionalProperties": True}

        min_value = int(spec["min_value"])
        max_value = int(spec["max_value"])
        properties = {
            key: {"type": "integer", "minimum": min_value, "maximum": max_value}
            for key in spec["keys"]
        }
        return {
            "type": "object",
            "properties": properties,
            "required": list(spec["keys"]),
            "additionalProperties": False,
        }
