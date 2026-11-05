"""InternVL2.x / 3.x native grounding contract.

InternVL's grounding output uses ``<ref>…</ref><box>[[x1,y1,x2,y2], …]</box>``
special tokens (not JSON). Coordinates are integers in the **[0, 1000]
normalised frame** — per the OpenGVLab documentation and ms-swift docs:
"each coordinate is rounded to integers after normalisation by image
width/height to 1000". Multiple boxes under one ``<ref>`` are permitted
(same-class multi-instance).

To keep the rest of the pipeline unchanged, this contract **re-encodes
the ref/box output into the same** ``[{bbox_2d, label}, …]`` **JSON
shape Qwen grounding produces**. The eval-time normaliser then treats
InternVL and Qwen3-VL records identically (both /1000 dispatch).

Known pitfalls handled by the parser:

* Closing-only tags (``</box>`` without ``<box>``) — rare but observed
* Plain ``name[[...]]`` without ``<ref>`` wrapper — fallback extractor
* Free prose around the tags — ignored
* Malformed coordinates (< 4 numbers) — box dropped, others kept

The contract is dual-mode (inherits the same fallback pattern as
:class:`~surgagent.agents.structured_output.qwen_grounding.QwenGroundingContract`)
so dataset-wide sweeps that also include phase_recognition /
tool_detection don't break — those non-grounding tasks go through
:class:`~surgagent.agents.structured_output.vllm.VLLMDirectAnswerContract`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from benchmarks.grounding_normalization import INTERNVL_NORMALIZED_1000
from surgagent.agents.structured_output.base import (
    LLMResponse,
    ParsedText,
    StructuredOutputContract,
)
from surgagent.agents.structured_output.vllm import (
    VLLMDirectAnswerContract,
    VLLMGuidedContract,
)
from surgagent.core.schema import ActionParseError, AgentStep, ToolSchema


# Tasks the InternVL grounding prompt applies to. Same registry as Qwen
# (cholect50 / tool_localization today); extending to other bbox-GT tasks
# only requires shipping a ``templates/<task>_internvl.txt`` next to the
# JSONL and adding the ``(dataset, task)`` pair here.
_INTERNVL_GROUNDING_TASKS: set[tuple[str, str]] = {
    ("cholect50", "tool_localization"),
}


# ``<ref>label</ref>\s*<box>[[x1,y1,x2,y2], [x1,y1,x2,y2], ...]</box>``
# plus a forgiving variant with a missing ``<box>`` opener.
_REF_BOX_PATTERN = re.compile(
    r"<ref>\s*(.*?)\s*</ref>\s*(?:<box>\s*)?\[\[(.*?)\]\]\s*(?:</box>)?",
    re.DOTALL | re.IGNORECASE,
)

# Fallback: ``name[[x1,y1,x2,y2], ...]`` without any ref/box tags. Used
# when the model abandons the tag syntax altogether (seen occasionally
# on prompt variants). The capture group 1 is the label, 2 is the
# inner box list.
_NAME_BOX_PATTERN = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_\- ]{0,30}?)\s*\[\[(.*?)\]\]",
    re.DOTALL,
)

# Each coordinate quadruple inside the inner ``[[...]]``.
_QUAD_PATTERN = re.compile(
    r"([-+]?\d+(?:\.\d+)?)\s*,\s*"
    r"([-+]?\d+(?:\.\d+)?)\s*,\s*"
    r"([-+]?\d+(?:\.\d+)?)\s*,\s*"
    r"([-+]?\d+(?:\.\d+)?)"
)


def _parse_ref_box_output(raw: str) -> list[dict]:
    """Extract ``[{bbox_2d, label}, …]`` from InternVL's ref/box syntax.

    Iterates every ``<ref>…</ref><box>[[...]]</box>`` match; within each
    match, extracts every 4-number quadruple so same-ref multi-instance
    is preserved. Falls through to the unwrapped ``name[[...]]`` pattern
    when no ref/box tags are present in the response (rare but observed).
    """
    items: list[dict] = []
    matches = _REF_BOX_PATTERN.findall(raw)
    if not matches:
        matches = _NAME_BOX_PATTERN.findall(raw)
    for label, quads_text in matches:
        label_clean = label.strip()
        for m in _QUAD_PATTERN.finditer(quads_text):
            try:
                bbox = [float(m.group(i)) for i in range(1, 5)]
            except (TypeError, ValueError):
                continue
            items.append({"bbox_2d": bbox, "label": label_clean})
    return items


class InternVLGroundingContract(StructuredOutputContract):
    """Dual-mode contract for InternVL2.x / 3.x native grounding.

    Grounding mode (task in ``_INTERNVL_GROUNDING_TASKS``):
      * User-turn goal is replaced with ``templates/<task>_internvl.txt``
        which instructs InternVL to emit ``<ref>…</ref><box>[[…]]</box>``
      * No ``guided_json`` — xgrammar can't express the ref/box syntax;
        constraining here would destroy the native output distribution
      * ``parse()`` extracts every ref/box tuple and re-encodes as the
        same ``[{bbox_2d, label}, …]`` JSON the Qwen grounding contract
        produces — downstream normalizer handles them interchangeably

    Non-grounding mode: delegates to ``VLLMDirectAnswerContract`` so
    dataset-wide sweeps that also cover phase_recognition / tool_detection
    / etc. still work without a separate launcher branch.
    """

    # Stamped into ``metadata.agent_config.bbox_convention`` for eval-time
    # coordinate normalisation. Maps to the /1000 path in
    # ``benchmarks.grounding_normalization.normalize_qwen_bbox_prediction``
    # (the function is "qwen-named" but model-agnostic in practice).
    COORD_CONVENTION: str = INTERNVL_NORMALIZED_1000
    TEMPLATE_SUFFIX: str = "internvl"
    # No smart_resize needed on the /1000 path — kept here for symmetry
    # with the Qwen contract classes so run_batch can stamp the field.
    SMART_RESIZE_FACTOR: int = 28
    # Perceive proposals land in the same [0, 1000] xyxy frame InternVL
    # emits natively, so the agent can paste ``bbox_2d`` straight into a
    # ``<ref>/<box>[[...]]</box>`` answer without rescaling.
    PERCEIVE_BBOX_CONVENTION: str = "normalized_1000"

    def __init__(self) -> None:
        super().__init__()
        self._data_root: Path | None = None
        self._current_task: tuple[str, str] | None = None
        self._fallback: VLLMDirectAnswerContract = VLLMDirectAnswerContract()
        # Tool-mode delegate (see ``QwenGroundingContract``): xgrammar
        # enforces the ``{reasoning?, action_call}`` envelope so InternVL
        # can't emit a bare ``<ref>/<box>[[...]]</box>`` string and get
        # rejected as an unknown tool. In tool mode the submit answer
        # is instead ``[{bbox_2d, label}]`` (same native [0, 1000] frame,
        # just wrapped in the tool envelope) — eval-time normalization
        # reads this via the stamped ``bbox_convention``.
        self._tool_guided: VLLMGuidedContract = VLLMGuidedContract()
        self._tools_available: bool = False

    def _is_grounding_task(self) -> bool:
        if self._current_task is None:
            return True
        return self._current_task in _INTERNVL_GROUNDING_TASKS

    @staticmethod
    def _grounding_tool_mode(tools: list[ToolSchema]) -> bool:
        return bool(tools)

    def set_reasoning_mode(self, mode: str) -> None:
        super().set_reasoning_mode(mode)
        self._fallback.set_reasoning_mode(mode)
        self._tool_guided.set_reasoning_mode(mode)

    def set_enable_cot_prompt(self, flag: bool) -> None:
        super().set_enable_cot_prompt(flag)
        self._fallback.set_enable_cot_prompt(flag)
        self._tool_guided.set_enable_cot_prompt(flag)

    def set_data_root(self, data_root: str | Path) -> None:
        self._data_root = Path(data_root) if data_root else None

    def set_runtime_context(self, observation: dict[str, Any]) -> None:
        dataset: str | None = None
        task: str | None = None
        for container_name in ("metadata", "context"):
            container = observation.get(container_name)
            if isinstance(container, dict):
                d = container.get("dataset")
                t = container.get("task")
                if isinstance(d, str) and d and dataset is None:
                    dataset = d
                if isinstance(t, str) and t and task is None:
                    task = t
                if dataset and task:
                    break
        self._current_task = (dataset, task) if dataset and task else None

        if not self._is_grounding_task():
            self._fallback.set_runtime_context(observation)
            return

        goal = self._load_grounding_goal(
            dataset=self._current_task[0],
            task=self._current_task[1],
            surgery_type=self._surgery_type_from_observation(observation),
        )
        if goal:
            observation["goal"] = goal

    def system_prompt_suffix(self, tools: list[ToolSchema]) -> str:
        self._tools_available = self._grounding_tool_mode(tools)
        if self._is_grounding_task():
            if self._tools_available:
                return self._tool_guided.system_prompt_suffix(tools)
            return ""
        return self._fallback.system_prompt_suffix(tools)

    def request_kwargs(self, tools: list[ToolSchema]) -> dict[str, Any]:
        if self._is_grounding_task():
            if self._grounding_tool_mode(tools):
                return self._tool_guided.request_kwargs(tools)
            return {}
        return self._fallback.request_kwargs(tools)

    def returns_text_response(self) -> bool:
        if self._is_grounding_task() and self._tools_available:
            return False
        return True

    def parse(
        self, response: LLMResponse,
    ) -> AgentStep | ParsedText | ActionParseError:
        if not self._is_grounding_task():
            return self._fallback.parse(response)

        # Tool-mode: xgrammar has already produced a schema-valid envelope
        # — VLLMGuidedContract extracts the ``{action, params}`` ActionStep
        # and the submit ``params.answer`` is in native [0, 1000] via the
        # convention-aware submit schema.
        if self._tools_available:
            return self._tool_guided.parse(response)

        raw = response.content or ""
        items = _parse_ref_box_output(raw)

        # Return an empty list (not a parse error) when InternVL emits
        # nothing parseable — that's a legitimate "no instrument visible"
        # answer downstream ``compute_localization_metrics`` handles as n_pred=0.
        return ParsedText(
            text=json.dumps(items, ensure_ascii=False),
            reasoning=None,
            raw=raw,
        )

    # ------------------------------------------------------------------
    # Template + label rendering (shared shape with QwenGroundingContract)
    # ------------------------------------------------------------------

    def _load_grounding_goal(
        self,
        *,
        dataset: str,
        task: str,
        surgery_type: str,
    ) -> str | None:
        if self._data_root is None:
            return None
        tmpl_path = (
            Path(self._data_root) / dataset / "templates"
            / f"{task}_{self.TEMPLATE_SUFFIX}.txt"
        )
        if not tmpl_path.is_file():
            return None
        try:
            tmpl = tmpl_path.read_text(encoding="utf-8").strip()
        except OSError:
            return None

        labels_path = Path(self._data_root) / dataset / "labels" / f"{task}.txt"
        labels_str = ""
        if labels_path.is_file():
            labels_str = "\n".join(
                line.strip()
                for line in labels_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        return tmpl.replace("{labels}", labels_str).replace(
            "{surgery_type}", surgery_type or "a surgical procedure"
        )

    @staticmethod
    def _surgery_type_from_observation(observation: dict[str, Any]) -> str:
        for container_name in ("metadata", "context"):
            container = observation.get(container_name)
            if isinstance(container, dict):
                st = container.get("surgery_type")
                if isinstance(st, str) and st.strip():
                    return st.strip()
        return ""
