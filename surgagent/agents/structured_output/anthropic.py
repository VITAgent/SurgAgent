"""
Anthropic structured-output contracts built on top of Claude tool use.

These contracts force Claude to emit one structured tool call whose input
schema mirrors the OpenAI-native JSON shapes already used elsewhere in the
repo. That keeps parsed outputs and saved raw JSON payloads aligned across
backends even though the underlying API carrier differs.

Robustness note
---------------
Anthropic's tool ``input_schema`` is a best-effort hint, not a hard
constraint (unlike OpenAI's ``response_format`` strict mode). Claude
Haiku in particular has been observed to violate the schema in three
recurring ways:

  1. ``action_call`` returned as a JSON-stringified object with a
     trailing Llama-style ``</invoke>`` tag (``"{...}\n</invoke>"``).
  2. ``action_call`` returned as a JSON-stringified object with one
     extra closing brace (``"{...}}}"``).
  3. The whole structure flattened — ``action_call`` missing entirely
     and the params lifted to the top level of the payload alongside
     ``reasoning``.

The parser below recovers from all three before falling back to the
loop's repair-and-retry path.
"""

from __future__ import annotations

import json
import re
from typing import Any

from surgagent.agents.structured_output.base import LLMResponse
from surgagent.agents.structured_output.openai import OpenAIDirectAnswerContract, OpenAIStructuredContract
from surgagent.core.schema import ActionCall, ActionParseError, AgentStep, ToolSchema


# Claude has been observed to leak a Llama-style XML function-call template
# into ``action_call`` instead of returning the structured object the schema
# requires (e.g. ``"\n<parameter name=\"action\">perceive"``). This regex
# pulls the action name out of that pattern so we can recover gracefully.
_XML_PARAM_ACTION_RE = re.compile(r'<parameter\s+name=["\']action["\']>\s*([A-Za-z0-9_]+)')


def _strip_invalid_json_tail(text: str) -> str:
    """Trim trailing non-JSON content from a stringified JSON object.

    Walks the string tracking brace depth (string-aware) and returns
    the slice ending at the position where depth first returns to
    zero. Handles two observed failure modes in a single pass:
    Llama-style ``</invoke>`` closer tags after the object, and one
    extra over-close brace (``...}}}``). Returns ``text`` unchanged
    when it doesn't begin with ``{``.
    """
    s = text.lstrip()
    if not s.startswith("{"):
        return text
    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(s):
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[: i + 1]
    return text


def _coerce_string_action_call(
    action_call_str: str, payload: dict[str, Any]
) -> dict[str, Any] | str:
    """Try to recover a proper action_call dict when Claude emits a string.

    Three failure modes are handled, in order:

    * ``action_call`` is JSON-stringified object content — parse directly.
    * ``action_call`` is JSON content with trailing junk (Llama-style
      ``</invoke>``, extra ``}``, etc.) — re-parse after trimming via
      :func:`_strip_invalid_json_tail`.
    * ``action_call`` contains an XML function-call template fragment
      (``<parameter name="action">NAME``); pair the extracted action
      with the payload's top-level ``params`` (if any).

    Returns a dict on successful recovery, or the original string on
    failure (so caller can surface a parse error).
    """
    for candidate in (action_call_str, _strip_invalid_json_tail(action_call_str)):
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed

    match = _XML_PARAM_ACTION_RE.search(action_call_str)
    if match:
        params = payload.get("params")
        if not isinstance(params, dict):
            params = {}
        return {"action": match.group(1), "params": params}

    return action_call_str


def _recover_flat_action_call(
    payload: dict[str, Any], tools: list[ToolSchema]
) -> dict[str, Any] | None:
    """Reconstruct an ``action_call`` when Claude flattens the schema.

    Two flattening patterns are recognised:

    * Top-level ``action`` (string) and ``params`` (object) — lift them
      into the expected nested shape.
    * Top-level params lifted alongside ``reasoning`` with no ``action``
      field (e.g. ``{"reasoning": ..., "query": ..., "knowledge_type": ...}``).
      Match the leaf-key set against each registered tool's parameter
      shape; if exactly one tool matches, infer that action and fold the
      keys into ``params``.

    Returns ``None`` when no unambiguous reconstruction is possible.
    """
    action = payload.get("action")
    params = payload.get("params")
    if isinstance(action, str) and isinstance(params, dict):
        return {"action": action, "params": params}

    leaf_keys = {
        k for k in payload.keys()
        if k not in ("reasoning", "action", "params", "action_call")
    }
    if not leaf_keys:
        return None

    candidates: list[str] = []
    for tool in tools:
        param_names = {p.name for p in tool.parameters}
        required = {p.name for p in tool.parameters if p.required}
        if required.issubset(leaf_keys) and leaf_keys.issubset(param_names):
            candidates.append(tool.name)
    if len(candidates) == 1:
        return {
            "action": candidates[0],
            "params": {k: payload[k] for k in leaf_keys},
        }
    return None


def _tool_use_payload(
    response: LLMResponse,
    *,
    expected_name: str,
) -> dict[str, Any] | ActionParseError:
    for tool_call in response.tool_calls or []:
        if not isinstance(tool_call, dict):
            continue
        if tool_call.get("name") != expected_name:
            continue
        payload = tool_call.get("input")
        if isinstance(payload, dict):
            return payload
        return ActionParseError(
            raw=response.content or "",
            reason=f"Anthropic tool '{expected_name}' returned non-object input payload.",
        )

    return ActionParseError(
        raw=response.content or "",
        reason=f"Anthropic response did not include expected tool '{expected_name}'.",
    )


class AnthropicStructuredContract(OpenAIStructuredContract):
    """Anthropic tool-use contract mirroring the OpenAI step JSON shape."""

    TOOL_NAME = "emit_agent_step"

    def __init__(self) -> None:
        super().__init__()
        self._last_tools: list[ToolSchema] = []

    def system_prompt_suffix(self, _tools: list[ToolSchema]) -> str:
        return self.cot_preamble()

    def request_kwargs(self, tools: list[ToolSchema]) -> dict[str, Any]:
        # Cache the tool list so ``parse`` can use it for shape-based
        # recovery when Claude flattens ``action_call`` into top-level
        # fields without an ``action`` marker.
        self._last_tools = list(tools)
        return {
            "tools": [
                {
                    "name": self.TOOL_NAME,
                    "description": (
                        "Emit exactly one structured agent step. Output MUST match the "
                        "input_schema exactly: an object with a brief 'reasoning' string "
                        "(when reasoning is enabled) plus an 'action_call' OBJECT "
                        "containing 'action' (string, name of the tool to call) and "
                        "'params' (object, parameters for that tool). "
                        'Example: {"reasoning":"need a closer look at the instrument tip",'
                        '"action_call":{"action":"perceive",'
                        '"params":{"frame":"current","granularity":"coarse"}}}. '
                        "Do NOT serialize action_call as a JSON string. Do NOT emit "
                        "<invoke>, <parameter>, or any other XML tags. Do NOT put "
                        "the tool's params at the top level — they MUST be nested "
                        "under action_call.params."
                    ),
                    "input_schema": self._step_schema(tools),
                }
            ],
            "tool_choice": {"type": "tool", "name": self.TOOL_NAME},
        }

    def parse(self, response: LLMResponse) -> AgentStep | ActionParseError:
        payload = _tool_use_payload(response, expected_name=self.TOOL_NAME)
        if isinstance(payload, ActionParseError):
            return payload

        raw = json.dumps(payload, ensure_ascii=True)
        action_call = payload.get("action_call")
        if isinstance(action_call, str):
            action_call = _coerce_string_action_call(action_call, payload)
        if not isinstance(action_call, dict):
            recovered = _recover_flat_action_call(payload, self._last_tools)
            if recovered is not None:
                action_call = recovered
        if not isinstance(action_call, dict):
            return ActionParseError(
                raw=raw,
                reason="Anthropic structured step is missing object field 'action_call'.",
            )

        action = ActionCall.parse(json.dumps(action_call, ensure_ascii=True))
        if isinstance(action, ActionParseError):
            return action

        reasoning = None
        if self.reasoning_enabled():
            reasoning_value = payload.get("reasoning")
            if reasoning_value is not None and not isinstance(reasoning_value, str):
                return ActionParseError(
                    raw=raw,
                    reason="Anthropic structured step returned non-string 'reasoning'.",
                )
            reasoning = reasoning_value.strip() if isinstance(reasoning_value, str) else None
            reasoning = reasoning or None

        return AgentStep(reasoning=reasoning, action_call=action, raw=raw)

    def repair_prompt(self, error: str) -> str:
        return (
            f"Your previous tool call was rejected: {error}\n\n"
            "Re-emit the emit_agent_step tool call with action_call as a "
            "nested OBJECT, not a string. Required shape:\n"
            '  {"reasoning": "<one sentence>", '
            '"action_call": {"action": "<tool_name>", "params": {<tool_params>}}}\n'
            "Strict rules:\n"
            "  - action_call MUST be an object literal, never a JSON string.\n"
            "  - Do NOT include <invoke>, <parameter>, or any XML tags.\n"
            "  - Do NOT put the tool's params at the top level; nest them "
            "under action_call.params.\n"
            "  - Emit exactly one tool call and stop."
        )


class AnthropicDirectAnswerContract(OpenAIDirectAnswerContract):
    """Anthropic tool-use contract mirroring the OpenAI direct-answer JSON shape."""

    TOOL_NAME = "emit_direct_answer"

    def system_prompt_suffix(self, _tools: list[ToolSchema]) -> str:
        return self.cot_preamble()

    def request_kwargs(self, _tools: list[ToolSchema]) -> dict[str, Any]:
        return {
            "tools": [
                {
                    "name": self.TOOL_NAME,
                    "description": (
                        "Emit exactly one structured direct-answer object matching the required "
                        "reasoning and answer schema for the current task."
                    ),
                    "input_schema": self._answer_schema(),
                }
            ],
            "tool_choice": {"type": "tool", "name": self.TOOL_NAME},
        }

    def parse(self, response: LLMResponse):
        payload = _tool_use_payload(response, expected_name=self.TOOL_NAME)
        if isinstance(payload, ActionParseError):
            return payload

        response.content = json.dumps(payload, ensure_ascii=True)
        return super().parse(response)
