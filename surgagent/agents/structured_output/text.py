"""
TextJSONContract — default text-based tool calling.

Instructs the model via the system prompt to output a JSON object, then
parses the raw text response.  No API-level constraints are applied.

Compatible with any model that follows text instructions, including older
OpenAI models, vLLM-served models without guided decoding, and HuggingFace
local models.

This file also includes ``DirectAnswerContract`` for no-tool direct answering.
It follows the same prompt-and-parse workflow, but asks for a small JSON object
instead of a tool-call JSON action.
"""

from __future__ import annotations

import json
import re

from surgagent.agents.structured_output.base import (
    LLMResponse,
    ParsedText,
    StructuredOutputContract,
    extract_step_reasoning,
)
from surgagent.core.schema import ActionCall, ActionParseError, AgentStep, ToolSchema

# Instruction injected into the system prompt telling the model how to format
# its response.  Referenced here so it stays in sync with what parse() expects.
ACTION_FORMAT = (
    # The rationale line is intentionally outside the JSON action object so
    # text-only backends can emit free-form reasoning without changing the
    # constrained action schema consumed by the environment.
    "Optionally start with one short line in this format:\n"
    "  Reasoning: <brief rationale for the next action>\n"
    "Then respond with ONLY one JSON object in this exact format:\n"
    '  {"action": "<tool_name>", "params": {<key>: <value>, ...}}\n'
    "Do not include any text after the JSON object."
)

ACTION_ONLY_FORMAT = (
    "Respond with ONLY one JSON object in this exact format:\n"
    '  {"action": "<tool_name>", "params": {<key>: <value>, ...}}\n'
    "Do not include any text before or after the JSON object."
)

_SCALAR_ANSWER_KIND = "scalar_text"
_LABEL_LIST_ANSWER_KIND = "label_list"
_TRIPLET_LIST_ANSWER_KIND = "triplet_list"
_BOX_LIST_ANSWER_KIND = "box_list"
_DICT_OBJECT_ANSWER_KIND = "dict_object"

_LABEL_LIST_TASKS = {"tool_detection", "action_recognition"}
_TRIPLET_LIST_TASKS = {"triplet_detection"}
_BOX_LIST_TASKS = {"tool_localization"}
_MAX_PARSED_TRIPLETS = 5
_RUBRIC_TASK_SPECS: dict[str, dict[str, object]] = {
    "cvs_assessment": {
        "keys": ("c1", "c2", "c3"),
        "min_value": 0,
        "max_value": 2,
    },
    "skill_assessment": {
        "keys": (
            "depth_perception",
            "bimanual_dexterity",
            "efficiency",
            "tissue_handling",
            "case_difficulty",
        ),
        "min_value": 1,
        "max_value": 5,
    },
    "calot_skill_assessment": {
        "keys": (
            "depth_perception",
            "bimanual_dexterity",
            "efficiency",
            "tissue_handling",
            "case_difficulty",
        ),
        "min_value": 1,
        "max_value": 5,
    },
    "dissection_skill_assessment": {
        "keys": (
            "depth_perception",
            "bimanual_dexterity",
            "efficiency",
            "tissue_handling",
            "case_difficulty",
        ),
        "min_value": 1,
        "max_value": 5,
    },
}



def submit_answer_schema(
    task_name: str | None,
    *,
    bbox_convention: str = "normalized_01",
) -> dict[str, object]:
    """Per-task JSON Schema for a SubmitTool ``answer`` payload.

    Mirrors :meth:`VLLMDirectAnswerContract._answer_value_schema` so tool
    mode (C0) and no-tool share the exact same ``answer`` shape per task.
    This is the fix for issue #100: without a task-aware schema on
    SubmitTool's ``params.answer``, tool mode degrades list tasks into
    scalars (e.g. ``"ligasure"`` instead of ``["ligasure"]``).

    - ``tool_detection`` / ``action_recognition`` / ``triplet_detection``
      → ``list[str]``
    - ``cvs_assessment`` / ``*_skill_assessment`` → rubric dict
    - localization tasks → ``list[{instrument,x1,y1,w,h}]`` in the default
      ``normalized_01`` frame, or ``list[{bbox_2d,label}]`` (xyxy ints) when
      a grounding contract has pinned a native-frame ``bbox_convention``
      (``normalized_1000`` / ``qwen_pixel_resized`` / ``claude_pixel_resized``).
    - everything else (phase_recognition, …) → ``string``
    """
    if task_name in _LABEL_LIST_TASKS or task_name in _TRIPLET_LIST_TASKS:
        return {"type": "array", "items": {"type": "string"}}
    if task_name in _BOX_LIST_TASKS:
        if bbox_convention == "normalized_01":
            return {
                "type": "array",
                "items": {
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
                },
            }
        # Grounding-native frame: xyxy ints in ``bbox_2d`` plus a free-form
        # ``label`` string. Eval-time normalization (grounding_normalization.
        # rewrite_predictions_for_qwen_grounding) converts back to xywh
        # before metric dispatch, keyed off the stamped bbox_convention.
        return {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bbox_2d": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "label": {"type": "string"},
                },
                "required": ["bbox_2d", "label"],
                "additionalProperties": False,
            },
        }
    if task_name in _RUBRIC_TASK_SPECS:
        spec = _RUBRIC_TASK_SPECS[task_name]
        min_v = int(spec["min_value"])
        max_v = int(spec["max_value"])
        return {
            "type": "object",
            "properties": {
                key: {"type": "integer", "minimum": min_v, "maximum": max_v}
                for key in spec["keys"]
            },
            "required": list(spec["keys"]),
            "additionalProperties": False,
        }
    return {"type": "string"}


def _direct_answer_framing(reasoning: bool) -> list[str]:
    """Mode-aware no-tool CoT instructions layered after the base prompt.

    A plain chain-of-thought, not an agent-style task decomposition: no-tool
    answers in a single shot, so there is nothing to plan or gather. With
    reasoning on the step-by-step thinking goes into the ``reasoning`` field;
    with reasoning off the model answers directly.
    """
    if reasoning:
        return [
            'Think through the question step by step in the "reasoning" field, '
            "then decide.",
            'In the "answer" field, return only the final answer in the '
            "required schema. Do not include any explanation there.",
            "",
        ]
    return []


def _direct_answer_format(
    answer_example: object,
    *,
    reasoning: bool,
    empty_list_meaning: str | None = None,
    guidance_lines: list[str] | None = None,
) -> str:
    payload: dict[str, object] = {"answer": answer_example}
    if reasoning:
        payload = {"reasoning": "<step-by-step reasoning>", **payload}

    lines = _direct_answer_framing(reasoning)
    lines += [
        "Respond with ONLY one JSON object in this exact format:",
        f"  {json.dumps(payload, ensure_ascii=True)}",
    ]
    if empty_list_meaning is not None:
        lines.append(
            f'If there are no {empty_list_meaning}, return an empty list for "answer".'
        )
    if guidance_lines:
        lines.extend(guidance_lines)
    lines.append("Do not output markdown code fences or extra commentary.")
    return "\n".join(lines)


class TextJSONContract(StructuredOutputContract):
    """Prompt-based JSON parsing — no API-level output constraints.

    System prompt: ACTION_FORMAT instruction + tool descriptions via
    ``ToolSchema.to_text()``.

    Request kwargs: none (plain chat completions call).

    Parse: extract an optional ``Reasoning: ...`` line plus an
    :class:`ActionCall` from the raw text response.
    """

    def system_prompt_suffix(self, tools: list[ToolSchema]) -> str:
        parts = [ACTION_FORMAT if self.reasoning_enabled() else ACTION_ONLY_FORMAT]
        if tools:
            tool_block = "\n".join(s.to_text() for s in tools)
            parts.append(f"Available tools:\n{tool_block}")
        return self.cot_preamble() + "\n\n".join(parts)

    def parse(self, response: LLMResponse) -> AgentStep | ActionParseError:
        raw = response.content or ""
        reasoning = extract_step_reasoning(raw) if self.reasoning_enabled() else None
        action = ActionCall.parse(raw)
        if isinstance(action, ActionParseError):
            return action
        # Normalize prompt-level rationale into the shared step-level shape used
        # by the rest of the stack, regardless of which backend produced it.
        return AgentStep(reasoning=reasoning, action_call=action, raw=raw)

    def repair_prompt(self, error: str) -> str:
        if not self.reasoning_enabled():
            return (
                f"Parse error: {error}. "
                'Please respond with exactly one valid JSON object matching the format '
                '{"action": "...", "params": {...}}'
            )
        return (
            f"Parse error: {error}. "
            "Please optionally provide a short 'Reasoning: ...' line and then "
            'respond with exactly one valid JSON object matching the format '
            '{"action": "...", "params": {...}}'
        )


class DirectAnswerContract(StructuredOutputContract):
    """Prompt-based direct answering — no API-level output constraints."""

    def __init__(self) -> None:
        super().__init__()
        self._current_task_name: str | None = None

    def set_runtime_context(self, observation: dict[str, object]) -> None:
        for container_name in ("metadata", "context"):
            container = observation.get(container_name)
            if isinstance(container, dict):
                task = container.get("task")
                if task:
                    self._current_task_name = str(task)
                    return
        self._current_task_name = None

    def _answer_kind(self) -> str:
        if self._current_task_name in _BOX_LIST_TASKS:
            return _BOX_LIST_ANSWER_KIND
        if self._current_task_name in _TRIPLET_LIST_TASKS:
            return _TRIPLET_LIST_ANSWER_KIND
        if self._current_task_name in _LABEL_LIST_TASKS:
            return _LABEL_LIST_ANSWER_KIND
        if self._current_task_name in _RUBRIC_TASK_SPECS:
            return _DICT_OBJECT_ANSWER_KIND
        return _SCALAR_ANSWER_KIND

    def _answer_example(self) -> object:
        kind = self._answer_kind()
        if kind == _LABEL_LIST_ANSWER_KIND:
            return ["<label1>", "<label2>"]
        if kind == _TRIPLET_LIST_ANSWER_KIND:
            # Two-element angle-bracket string example to match GT shape and
            # nudge the model away from the single-triplet default.
            return [
                "<instrument1, verb1, target1>",
                "<instrument2, verb2, target2>",
            ]
        if kind == _BOX_LIST_ANSWER_KIND:
            return [{"instrument": "<instrument>", "x1": 0.18, "y1": 0.24, "w": 0.31, "h": 0.19}]
        if kind == _DICT_OBJECT_ANSWER_KIND:
            spec = _RUBRIC_TASK_SPECS.get(self._current_task_name or "")
            if spec:
                min_value = int(spec["min_value"])
                max_value = int(spec["max_value"])
                span = max_value - min_value + 1
                return {
                    key: min_value + (idx % span)
                    for idx, key in enumerate(spec["keys"])
                }
            return {"field": 0}
        return "<direct answer>"

    def _empty_list_meaning(self) -> str | None:
        kind = self._answer_kind()
        if kind == _LABEL_LIST_ANSWER_KIND:
            return "valid labels"
        if kind == _TRIPLET_LIST_ANSWER_KIND:
            return "valid triplets"
        if kind == _BOX_LIST_ANSWER_KIND:
            return "valid detections"
        return None

    def _response_example_json(self) -> str:
        payload: dict[str, object] = {"answer": self._answer_example()}
        if self.reasoning_enabled():
            payload = {"reasoning": "<step-by-step reasoning>", **payload}
        return json.dumps(payload, ensure_ascii=True)

    def _example_guidance_lines(self) -> list[str]:
        kind = self._answer_kind()
        if kind == _BOX_LIST_ANSWER_KIND:
            return [
                "The example above shows the required JSON shape only.",
                "Do not copy the numeric example values; infer coordinates from the current image and keep them normalized to [0, 1].",
            ]
        if kind == _DICT_OBJECT_ANSWER_KIND:
            return [
                "The example above shows the required JSON shape only.",
                "Do not copy the numeric example values; assign each score independently from the current evidence.",
            ]
        if kind in {_LABEL_LIST_ANSWER_KIND, _TRIPLET_LIST_ANSWER_KIND}:
            if kind == _TRIPLET_LIST_ANSWER_KIND:
                return [
                    "The example above shows the required JSON shape only.",
                    "Do not copy the placeholder labels; use labels supported by the current task prompt.",
                    f"Only return the most certain distinct triplets visible in the frame; never enumerate speculative combinations or output more than {_MAX_PARSED_TRIPLETS} triplets.",
                ]
            return [
                "The example above shows the required JSON shape only.",
                "Do not copy the placeholder labels; use labels supported by the current task prompt.",
            ]
        return [
            "The example above shows the required JSON shape only.",
            "Do not copy placeholder text from the example; answer from the current input.",
        ]

    @staticmethod
    def _unexpected_keys(data: dict[str, object], allowed: set[str]) -> set[str]:
        return set(data) - allowed

    @staticmethod
    def _missing_keys(data: dict[str, object], required: set[str]) -> set[str]:
        return required - set(data)

    def _validate_top_level_object(self, raw: str, data: dict[str, object]) -> None | ActionParseError:
        required = {"answer"}
        if self.reasoning_enabled():
            required.add("reasoning")
        missing = self._missing_keys(data, required)
        if missing:
            keys = ", ".join(sorted(missing))
            return ActionParseError(
                raw=raw,
                reason=f"Model response is missing required top-level key(s) for {self._answer_kind()}: {keys}.",
            )

        extra = self._unexpected_keys(data, required)
        if extra:
            keys = ", ".join(sorted(extra))
            return ActionParseError(
                raw=raw,
                reason=f"Model response has unexpected top-level key(s) for {self._answer_kind()}: {keys}.",
            )
        return None

    @staticmethod
    def _ensure_reasoning_string(raw: str, reasoning: object) -> str | None | ActionParseError:
        if not isinstance(reasoning, str):
            return ActionParseError(
                raw=raw,
                reason="Model returned a non-string 'reasoning' field.",
            )
        stripped = reasoning.strip()
        return stripped or None

    @staticmethod
    def _normalize_scalar_text(raw: str, answer: object) -> str | ActionParseError:
        if not isinstance(answer, str):
            return ActionParseError(
                raw=raw,
                reason="Expected 'answer' to be a string for this task.",
            )
        return answer.strip()

    @staticmethod
    def _normalize_label_list(raw: str, answer: object) -> str | ActionParseError:
        if not isinstance(answer, list):
            return ActionParseError(
                raw=raw,
                reason="Expected 'answer' to be a list of strings for this task.",
            )

        labels: list[str] = []
        for idx, item in enumerate(answer):
            if not isinstance(item, str):
                return ActionParseError(
                    raw=raw,
                    reason=f"Expected label at index {idx} to be a string.",
                )
            label = item.strip()
            if not label:
                return ActionParseError(
                    raw=raw,
                    reason=f"Expected label at index {idx} to be a non-empty string.",
                )
            labels.append(label)
        return json.dumps(labels, ensure_ascii=True)

    @staticmethod
    def _normalize_triplet_string(item: str) -> str | None:
        stripped = item.strip()
        if not stripped or not stripped.startswith("<") or not stripped.endswith(">"):
            return None
        inner = stripped[1:-1]
        parts = [part.strip() for part in inner.split(",")]
        if len(parts) != 3 or any(not part for part in parts):
            return None
        instrument, verb, target = parts
        if any(re.search(r"[<>]", part) for part in parts):
            return None
        return f"<{instrument}, {verb}, {target}>"

    @classmethod
    def _normalize_triplet_item(cls, item: object) -> str | None:
        if isinstance(item, str):
            return cls._normalize_triplet_string(item)
        if not isinstance(item, dict):
            return None

        expected_keys = {"instrument", "verb", "target"}
        if set(item) != expected_keys:
            return None

        values: list[str] = []
        for key in ("instrument", "verb", "target"):
            value = item.get(key)
            if not isinstance(value, str) or not value.strip():
                return None
            values.append(value.strip())
        return f"<{values[0]}, {values[1]}, {values[2]}>"

    @staticmethod
    def _normalize_triplet_list(raw: str, answer: object) -> str | ActionParseError:
        """Accept a list of triplets and keep only well-formed entries.

        GT for cholect50/triplet_detection is stored as strings like
        ``"<grasper, grasp, gallbladder>"``. Empty list is a valid answer
        (frames with no triplets, ~16% of cholect50 test).
        """
        if not isinstance(answer, list):
            return ActionParseError(
                raw=raw,
                reason="Expected 'answer' to be a list of triplet strings for this task.",
            )

        normalized: list[str] = []
        seen: set[str] = set()
        invalid_count = 0
        for item in answer:
            triplet = DirectAnswerContract._normalize_triplet_item(item)
            if triplet is None:
                invalid_count += 1
                continue
            if triplet in seen:
                continue
            seen.add(triplet)
            normalized.append(triplet)
            if len(normalized) >= _MAX_PARSED_TRIPLETS:
                break

        if not normalized and invalid_count > 0:
            return ActionParseError(
                raw=raw,
                reason=(
                    "Expected 'answer' to contain at least one valid triplet in the "
                    '"<instrument, verb, target>" format.'
                ),
            )
        return json.dumps(normalized, ensure_ascii=True)

    @staticmethod
    def _normalize_box_list(raw: str, answer: object) -> str | ActionParseError:
        if not isinstance(answer, list):
            return ActionParseError(
                raw=raw,
                reason="Expected 'answer' to be a list of box objects for this task.",
            )

        normalized: list[dict[str, object]] = []
        expected_keys = {"instrument", "x1", "y1", "w", "h"}
        for idx, item in enumerate(answer):
            if not isinstance(item, dict):
                return ActionParseError(
                    raw=raw,
                    reason=f"Expected detection at index {idx} to be an object.",
                )
            if set(item) != expected_keys:
                return ActionParseError(
                    raw=raw,
                    reason=(
                        f"Expected detection at index {idx} to contain exactly the keys "
                        "instrument, x1, y1, w, h."
                    ),
                )

            instrument = item.get("instrument")
            if not isinstance(instrument, str) or not instrument.strip():
                return ActionParseError(
                    raw=raw,
                    reason=f"Expected detection field 'instrument' at index {idx} to be a non-empty string.",
                )

            detection: dict[str, object] = {"instrument": instrument.strip()}
            for key in ("x1", "y1", "w", "h"):
                value = item.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    return ActionParseError(
                        raw=raw,
                        reason=f"Expected detection field '{key}' at index {idx} to be numeric.",
                    )
                detection[key] = value
            normalized.append(detection)
        return json.dumps(normalized, ensure_ascii=True)

    def _normalize_dict_object(self, raw: str, answer: object) -> str | ActionParseError:
        if not isinstance(answer, dict):
            return ActionParseError(
                raw=raw,
                reason="Expected 'answer' to be an object for this task.",
            )

        spec = _RUBRIC_TASK_SPECS.get(self._current_task_name or "")
        if spec is None:
            return json.dumps(answer, ensure_ascii=True, sort_keys=True)

        expected_keys = tuple(spec["keys"])
        if set(answer) != set(expected_keys):
            return ActionParseError(
                raw=raw,
                reason=(
                    f"Expected 'answer' to contain exactly these keys for {self._current_task_name}: "
                    f"{', '.join(expected_keys)}."
                ),
            )

        min_value = int(spec["min_value"])
        max_value = int(spec["max_value"])
        normalized: dict[str, int] = {}
        for key in expected_keys:
            value = answer.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                return ActionParseError(
                    raw=raw,
                    reason=f"Expected rubric field '{key}' to be an integer.",
                )
            if not min_value <= value <= max_value:
                return ActionParseError(
                    raw=raw,
                    reason=(
                        f"Expected rubric field '{key}' to be between {min_value} and {max_value}."
                    ),
                )
            normalized[key] = value
        return json.dumps(normalized, ensure_ascii=True)

    def _normalize_answer(self, raw: str, answer: object) -> str | ActionParseError:
        kind = self._answer_kind()
        if kind == _LABEL_LIST_ANSWER_KIND:
            return self._normalize_label_list(raw, answer)
        if kind == _TRIPLET_LIST_ANSWER_KIND:
            return self._normalize_triplet_list(raw, answer)
        if kind == _BOX_LIST_ANSWER_KIND:
            return self._normalize_box_list(raw, answer)
        if kind == _DICT_OBJECT_ANSWER_KIND:
            return self._normalize_dict_object(raw, answer)
        return self._normalize_scalar_text(raw, answer)

    def _coerce_top_level_payload(
        self,
        raw: str,
        payload: object,
        *,
        mode_label: str,
    ) -> dict[str, object] | ActionParseError:
        if isinstance(payload, dict):
            if (
                not self.reasoning_enabled()
                and not payload
                and self._answer_kind() in {
                    _LABEL_LIST_ANSWER_KIND,
                    _TRIPLET_LIST_ANSWER_KIND,
                    _BOX_LIST_ANSWER_KIND,
                }
            ):
                return {"answer": []}
            return payload
        if (
            not self.reasoning_enabled()
            and self._answer_kind() in {
                _LABEL_LIST_ANSWER_KIND,
                _TRIPLET_LIST_ANSWER_KIND,
                _BOX_LIST_ANSWER_KIND,
            }
            and isinstance(payload, list)
        ):
            return {"answer": payload}
        return ActionParseError(
            raw=raw,
            reason=f"Model returned non-object JSON for {mode_label}.",
        )

    @staticmethod
    def _extract_first_json_object(text: str) -> str | None:
        start = text.find("{")
        if start < 0:
            return None

        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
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
                    return text[start : idx + 1]
        return None

    @staticmethod
    def _parse_json_payload(raw: str, *, mode_label: str) -> object | ActionParseError:
        text = raw.strip()
        if text.startswith("```") and text.endswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3:
                text = "\n".join(lines[1:-1]).strip()

        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            extracted = DirectAnswerContract._extract_first_json_object(text)
            if extracted is None:
                return ActionParseError(
                    raw=raw,
                    reason=f"Model returned invalid JSON for {mode_label}: {exc.msg}",
                )
            try:
                data = json.loads(extracted)
            except json.JSONDecodeError as extracted_exc:
                return ActionParseError(
                    raw=raw,
                    reason=f"Model returned invalid JSON for {mode_label}: {extracted_exc.msg}",
                )
        return data

    def system_prompt_suffix(self, _tools: list[ToolSchema]) -> str:
        return self.cot_preamble() + _direct_answer_format(
            self._answer_example(),
            reasoning=self.reasoning_enabled(),
            empty_list_meaning=self._empty_list_meaning(),
            guidance_lines=self._example_guidance_lines(),
        )

    def parse(self, response: LLMResponse) -> ParsedText | ActionParseError:
        raw = response.content or ""
        payload = self._parse_json_payload(
            raw,
            mode_label="no-tool reasoning mode" if self.reasoning_enabled() else "no-tool direct-answer mode",
        )
        if isinstance(payload, ActionParseError):
            return payload
        data = self._coerce_top_level_payload(
            raw,
            payload,
            mode_label="no-tool reasoning mode" if self.reasoning_enabled() else "no-tool direct-answer mode",
        )
        if isinstance(data, ActionParseError):
            return data

        validation_error = self._validate_top_level_object(raw, data)
        if isinstance(validation_error, ActionParseError):
            return validation_error

        reasoning: str | None = None
        if self.reasoning_enabled():
            reasoning = self._ensure_reasoning_string(raw, data.get("reasoning"))
            if isinstance(reasoning, ActionParseError):
                return reasoning

        answer_text = self._normalize_answer(raw, data.get("answer"))
        if isinstance(answer_text, ActionParseError):
            return answer_text

        return ParsedText(text=answer_text, reasoning=reasoning, raw=raw)

    def repair_prompt(self, error: str) -> str:
        return (
            f"Parse error: {error}. "
            'Please respond with exactly one valid JSON object like '
            f"{self._response_example_json()}"
        )

    def returns_text_response(self) -> bool:
        return True
