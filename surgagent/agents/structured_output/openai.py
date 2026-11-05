"""
OpenAIStructuredContract — response_format JSON schema.

Uses the OpenAI structured output API (``response_format`` with
``type: json_schema``) to guarantee the model emits valid JSON matching
the step schema. No text-level format instruction is needed in the
system prompt.

Compatible with: gpt-4o-2024-08-06 and later, o-series models.
Also works with any OpenAI-compatible endpoint that supports response_format.

Note on strict mode
-------------------
``strict: true`` is enforced by building an ``anyOf`` over per-tool branches in
``_action_schema``: each branch pins ``action`` to a single literal via ``enum``
and supplies that tool's own ``to_json_schema()`` for ``params``. ``_strictify``
recursively adds ``additionalProperties: false`` and lifts every property into
``required`` (OpenAI strict-mode rules). The end result is a schema OpenAI
refuses to violate at generation time, eliminating the
``'action' key missing from JSON`` failures we saw with the previous loose
schema.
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


def _strictify(schema: Any) -> Any:
    """Make a JSON schema OpenAI strict-mode compatible.

    OpenAI's structured outputs strict mode requires:
      * every object has ``additionalProperties: false``
      * every key in ``properties`` is listed in ``required``
      * no unsupported keywords (we only touch shape, not validators)

    This walks ``schema`` recursively and lifts those rules onto every
    object node and every ``items`` / ``anyOf`` / ``oneOf`` branch. It is
    idempotent: schemas that already comply pass through unchanged.

    The ``required``-everything rule is OpenAI's, not ours: it means a
    tool with optional params (e.g. perceive's ``granularity`` defaulting
    to ``"coarse"``) becomes a tool the model must always populate. That
    is fine in practice — the model just emits the default value — and
    is the price of zero parsing errors.
    """
    if not isinstance(schema, dict):
        return schema
    out = dict(schema)
    if "anyOf" in out:
        out["anyOf"] = [_strictify(s) for s in out["anyOf"]]
    if "oneOf" in out:
        out["oneOf"] = [_strictify(s) for s in out["oneOf"]]
    t = out.get("type")
    if t == "object" or "properties" in out:
        props = out.get("properties") or {}
        out["properties"] = {k: _strictify(v) for k, v in props.items()}
        out["required"] = list(props.keys())
        out["additionalProperties"] = False
    if t == "array" and "items" in out:
        out["items"] = _strictify(out["items"])
    # ParameterSchema renders ``type="any"`` as a schema with no ``type``
    # field (the JSON Schema "match anything" idiom). OpenAI strict mode
    # requires every property/leaf to declare a type, so fill in a broad
    # primitive union when nothing else has constrained the shape.
    if (
        "type" not in out
        and not any(k in out for k in ("anyOf", "oneOf", "allOf", "enum", "const", "$ref"))
    ):
        out["type"] = ["string", "number", "integer", "boolean", "null"]
    return out


class OpenAIStructuredContract(StructuredOutputContract):
    """OpenAI ``response_format`` JSON schema structured output.

    System prompt: tool descriptions via ``ToolSchema.to_text()``.
    No JSON format instruction needed — the API enforces the schema.

    Request kwargs: ``response_format`` with ``json_schema`` constraining
    an outer ``AgentStep`` object with optional ``reasoning`` plus nested
    ``action_call``.

    Parse: constrained step JSON plus a step-level wrapper preserving the
    optional ``reasoning`` field while keeping ``ActionCall`` narrow.
    """

    def system_prompt_suffix(self, tools: list[ToolSchema]) -> str:
        if not tools:
            return self.cot_preamble()
        tool_block = "\n".join(s.to_text() for s in tools)
        return f"{self.cot_preamble()}Available tools:\n{tool_block}"

    def request_kwargs(self, tools: list[ToolSchema]) -> dict[str, Any]:
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "agent_step",
                    "schema": self._step_schema(tools),
                    "strict": True,
                },
            }
        }

    def parse(self, response: LLMResponse) -> AgentStep | ActionParseError:
        raw = response.content or ""
        action = ActionCall.parse(self._action_json(raw))
        if isinstance(action, ActionParseError):
            return action
        reasoning = extract_step_reasoning(raw) if self.reasoning_enabled() else None
        return AgentStep(reasoning=reasoning, action_call=action, raw=raw)

    def _step_schema(self, tools: list[ToolSchema]) -> dict[str, Any]:
        """JSON schema for ``{"reasoning"?, "action_call": {...}}`` (strict)."""
        properties: dict[str, Any] = {
            "action_call": self._action_schema(tools),
        }
        required = ["action_call"]
        if self.reasoning_enabled():
            properties["reasoning"] = {
                "type": "string",
                "description": "Brief rationale for why the next action is appropriate.",
            }
            required = ["reasoning", "action_call"]
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    @staticmethod
    def _action_schema(tools: list[ToolSchema]) -> dict[str, Any]:
        """Per-tool ``anyOf`` so strict mode can validate (action, params) jointly.

        Each branch fixes ``action`` to a single literal via ``enum`` and pairs
        it with the tool's own params schema (rendered through ``_strictify``
        to satisfy OpenAI strict-mode requirements: every nested object has
        ``additionalProperties: false`` and every property is in ``required``).
        With one tool registered we collapse to that single branch.
        """
        branches = [
            {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": [t.name]},
                    "params": _strictify(t.to_json_schema()),
                },
                "required": ["action", "params"],
                "additionalProperties": False,
            }
            for t in tools
        ]
        if len(branches) == 1:
            return branches[0]
        return {"anyOf": branches}

    @staticmethod
    def _action_json(raw: str) -> str:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        action_call = data.get("action_call")
        if not isinstance(action_call, dict):
            return raw
        return json.dumps(action_call)


class OpenAIDirectAnswerContract(DirectAnswerContract):
    """OpenAI ``response_format`` JSON schema for no-tool direct answers."""

    def request_kwargs(self, _tools: list[ToolSchema]) -> dict[str, Any]:
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "direct_answer",
                    "schema": self._answer_schema(),
                    "strict": False,
                },
            }
        }

    def _answer_schema(self) -> dict[str, Any]:
        properties: dict[str, Any] = {
            "answer": self._answer_value_schema(),
        }
        required = ["answer"]
        if self.reasoning_enabled():
            properties["reasoning"] = {
                "type": "string",
                "description": "Optional brief rationale for the direct answer.",
            }
            required = ["reasoning", "answer"]
        return {
            "type": "object",
            "properties": properties,
            "required": required,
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
        }

    def _rubric_schema(self) -> dict[str, Any]:
        spec = _RUBRIC_TASK_SPECS.get(self._current_task_name or "")
        if spec is None:
            return {"type": "object"}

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
        }
