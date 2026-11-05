"""Qwen3-VL native grounding contract (Mode A: multi-object detection).

Prompts Qwen3-VL to emit bounding boxes in its native convention — JSON
with ``bbox_2d`` fields in **absolute pixel coordinates** of the
``smart_resize``-processed image, plus a ``label`` field. No guided
decoding (xgrammar would fight Qwen's trained output distribution). The
contract itself does not normalize coordinates; it preserves the raw
Qwen output in ``ParsedText.text`` so the episodic JSONL keeps exactly
what the model said. Downstream evaluation is responsible for the
pixel→[0,1] conversion using the source image dimensions (see
``benchmarks.grounding_normalization.normalize_qwen_bbox_prediction``).

The Qwen-specific format instructions live in the **user-turn goal**,
not the shared system prompt. Empirically, Qwen3-VL-Thinking follows
user-turn instructions far more reliably than system-prompt suffixes
(the default tool_localization template was winning against our
suffix). This contract therefore leaves ``system_prompt_suffix`` empty
(inherited from ``StructuredOutputContract``) and instead rewrites the
observation's ``goal`` in ``set_runtime_context`` whenever the active
task matches the set of grounding-eligible tasks.

Intended use: no-tool (single-turn direct answer) mode on
``cholect50/tool_localization`` and any task whose GT is a list of
bounding boxes in the ``{instrument, x1, y1, w, h}`` [0,1]-normalised
shape.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from benchmarks.grounding_normalization import (
    QWEN_NORMALIZED_1000,
    QWEN_PIXEL_RESIZED,
)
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


# Tasks whose GT is a list of ``{instrument, x1, y1, w, h}`` boxes — the
# only tasks where Qwen grounding prompts are meaningful. Adding a new
# dataset only requires appending its ``(dataset, task)`` pair here +
# shipping a ``templates/<task>_<suffix>.txt`` file next to the JSONL
# (suffix = ``qwen`` for Qwen3-VL / Thinking, ``qwen25`` for Qwen2.5-VL).
_QWEN_GROUNDING_TASKS: set[tuple[str, str]] = {
    ("cholect50", "tool_localization"),
}


_THINK_OPEN_PATTERN = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
_THINK_CLOSE = "</think>"
_JSON_ARRAY_PATTERN = re.compile(r"\[[\s\S]*\]", re.DOTALL)


def _strip_thinking(raw: str) -> str:
    """Strip a Qwen-style <think>…</think> reasoning block robustly.

    vLLM's built-in reasoning parser for Qwen3-VL-Thinking often passes back
    the reasoning prose **without** the opening ``<think>`` tag — only the
    closing ``</think>`` survives as a separator before the final answer.
    A naïve ``<think>.*?</think>`` regex therefore never matches and the
    multi-paragraph monologue (which is never valid JSON) gets fed straight
    into ``json.loads``. We fix both directions:

    * If ``</think>`` is present, take only the text after the LAST closer.
    * If it isn't, fall back to the original text (some models or
      reasoning_mode=off paths skip the reasoning block entirely).
    """
    text = raw
    # Drop any explicit opener(s) first — harmless if absent.
    text = _THINK_OPEN_PATTERN.sub("", text)
    if _THINK_CLOSE in text:
        text = text.rsplit(_THINK_CLOSE, 1)[-1]
    return text.strip()


def _extract_thinking(raw: str) -> str | None:
    """Pull out the ``<think>…</think>`` prose as a single string, or ``None``.

    The Thinking-variant models emit their private reasoning as a prose
    block that sometimes has both tags, sometimes only ``</think>`` (vLLM's
    reasoning parser may strip the opener). Anything before the last
    ``</think>`` — after dropping any stray ``<think>`` openers — counts
    as the reasoning block. Returns ``None`` when no closer is present so
    the contract can skip storing a noisy half-captured chunk.
    """
    if _THINK_CLOSE not in raw:
        return None
    pre = raw.rsplit(_THINK_CLOSE, 1)[0]
    pre = _THINK_OPEN_PATTERN.sub("", pre).strip()
    return pre or None


class QwenGroundingContract(StructuredOutputContract):
    """Single-turn no-tool contract for Qwen3-VL native grounding (Mode A).

    Default settings target **Qwen3-VL** (Thinking + Instruct variants)
    which empirically emit coordinates in the [0, 1000] frame and use
    the ``<task>_qwen.txt`` prompt template. For Qwen2.5-VL — which the
    2502.13923 tech report says uses resized pixel coords — use the
    :class:`Qwen25VLGroundingContract` subclass below.

    The contract is *minimal* by design: it parses Qwen's JSON verbatim
    without touching coordinates, so the raw model output survives in
    the JSONL and can be re-normalised downstream if the coord convention
    turns out to differ per model variant.
    """

    # Class-level knobs subclasses can override for a different Qwen variant.
    # * ``COORD_CONVENTION`` labels the bbox frame Qwen is emitting in;
    #   stamped into ``metadata.agent_config.bbox_convention`` by
    #   ``scripts.run_batch._normalize_contract_label`` so the evaluator
    #   knows how to convert back to [0, 1] xywh.
    # * ``TEMPLATE_SUFFIX`` selects which ``templates/<task>_<suffix>.txt``
    #   file gets swapped into the user-turn goal. Different Qwen versions
    #   were trained with different coordinate conventions — the prompt
    #   phrasing needs to match the training distribution for reliable
    #   output. ``qwen`` → ``<task>_qwen.txt`` (mentions [0, 1000]);
    #   ``qwen25`` → ``<task>_qwen25.txt`` (mentions pixel coords).
    # * ``SMART_RESIZE_FACTOR`` is only consumed on the pixel-resized
    #   normalisation path (28 for Qwen2/2.5-VL, 32 for Qwen3-VL).
    COORD_CONVENTION: str = QWEN_NORMALIZED_1000
    TEMPLATE_SUFFIX: str = "qwen"
    # Qwen3-VL uses patch_size=16 × merge_size=2 → factor=32. The
    # Qwen25VLGroundingContract subclass overrides this back to 28 for
    # Qwen2/2.5-VL (patch_size=14 × merge_size=2). The value is threaded
    # through via BatchRunner into env.perceive_smart_resize_factor and
    # stamped into EpisodeRecord.metadata.agent_config.bbox_smart_resize_factor
    # so eval reverses the resize with the matching factor.
    SMART_RESIZE_FACTOR: int = 32
    # Frame in which perceive() should report proposal bboxes so the agent
    # can paste them directly into its native grounding output. Matches
    # ``COORD_CONVENTION`` by construction (Qwen3-VL reads coords in the
    # same frame it writes them); BatchRunner propagates this to the env.
    PERCEIVE_BBOX_CONVENTION: str = "normalized_1000"

    def __init__(self) -> None:
        super().__init__()
        self._data_root: Path | None = None
        self._current_task: tuple[str, str] | None = None
        # Dual-mode fallback: when the active task isn't in
        # ``_QWEN_GROUNDING_TASKS`` (e.g. dataset-wide sweeps that also
        # include phase_recognition / tool_detection / triplet_detection),
        # delegate to the standard vLLM direct-answer contract so those
        # tasks still get the right prompt, guided_json schema, and
        # DirectAnswer parse path. The grounding-specific behaviour only
        # activates on tasks we explicitly registered above.
        self._fallback: VLLMDirectAnswerContract = VLLMDirectAnswerContract()
        # Tool-mode delegate used on grounding tasks when the env exposes
        # tools (``CONDITION=C1+`` with perceive/submit). We use
        # ``VLLMGuidedContract`` so xgrammar enforces the ``{reasoning?,
        # action_call: {action, params}}`` envelope at token level — this
        # prevents the model from emitting a bare ``[{bbox_2d, label}]`` JSON
        # that the env would reject as an unknown tool. Critically, the
        # submit tool's ``params.answer`` schema is convention-aware (see
        # ``submit_answer_schema(bbox_convention=...)`` and ``env.py``), so
        # under ``qwen_normalized_1000`` / ``qwen_pixel_resized`` the guided
        # schema forces native ``[{bbox_2d:[int×4], label:str}]`` output —
        # xgrammar and the grounding bbox convention coexist by design.
        self._tool_guided: VLLMGuidedContract = VLLMGuidedContract()
        # Remembered across the ``system_prompt_suffix`` → ``request_kwargs``
        # → ``parse`` sequence within one agent.act() call: whether the env
        # exposed tools this turn. Parse needs to know whether to dispatch
        # through TextJSON's {action, params} extractor (tool-mode) or the
        # legacy single-shot grounding JSON parser.
        self._tools_available: bool = False

    @staticmethod
    def _grounding_tool_mode(tools: list[ToolSchema]) -> bool:
        """Tool-calling path engaged when the env exposes at least one tool."""
        return bool(tools)

    def _is_grounding_task(self) -> bool:
        """True when the current task should use Qwen-native grounding.

        Default to True (grounding mode) when no runtime context has been
        set yet — matches the behaviour under the original single-purpose
        design and keeps unit tests that instantiate the contract without
        an observation working unchanged.
        """
        if self._current_task is None:
            return True
        return self._current_task in _QWEN_GROUNDING_TASKS

    def set_reasoning_mode(self, mode: str) -> None:
        super().set_reasoning_mode(mode)
        # Keep both delegates in sync so whichever path we route through
        # respects the same reasoning_mode flag without extra plumbing.
        self._fallback.set_reasoning_mode(mode)
        self._tool_guided.set_reasoning_mode(mode)

    def set_enable_cot_prompt(self, flag: bool) -> None:
        super().set_enable_cot_prompt(flag)
        # Same fan-out as set_reasoning_mode: the CoT preamble lives in
        # VLLMGuidedContract / VLLMDirectAnswerContract.system_prompt_suffix,
        # so the flag must be set on the actual delegate that builds the prompt.
        self._fallback.set_enable_cot_prompt(flag)
        self._tool_guided.set_enable_cot_prompt(flag)

    def request_kwargs(self, tools: list[ToolSchema]) -> dict[str, Any]:
        if self._is_grounding_task():
            if self._grounding_tool_mode(tools):
                # Tool-mode: delegate to VLLMGuidedContract so xgrammar
                # enforces the ``{reasoning?, action_call}`` envelope. The
                # submit tool's ``params.answer`` schema is already
                # convention-aware (bbox_2d) via ``submit_answer_schema``.
                return self._tool_guided.request_kwargs(tools)
            # No-tool single-shot: no guided_json — xgrammar would force a
            # schema Qwen wasn't trained on for the bare grounding JSON and
            # measurably hurts zero-shot accuracy.
            return {}
        return self._fallback.request_kwargs(tools)

    def system_prompt_suffix(self, tools: list[ToolSchema]) -> str:
        # Latch tool availability for this turn so ``parse`` can route
        # between the tool-mode (guided) and single-shot grounding paths.
        self._tools_available = self._grounding_tool_mode(tools)
        if self._is_grounding_task():
            if self._tools_available:
                # Expose the tool catalogue via VLLMGuidedContract — it
                # lists ``Available tools: ...`` with each tool's description
                # and params, matching the xgrammar-enforced envelope.
                return self._tool_guided.system_prompt_suffix(tools)
            # No-tool path: format instructions live in the user-turn goal
            # (injected by ``set_runtime_context``), suffix stays empty.
            return ""
        return self._fallback.system_prompt_suffix(tools)

    def returns_text_response(self) -> bool:
        # Only the no-tool single-shot path returns raw grounding text. In
        # tool mode parse() hands back an ``AgentStep`` so the agent needs
        # the structured return path (same as the fallback).
        if self._is_grounding_task() and self._tools_available:
            return False
        return True

    def set_data_root(self, data_root: str | Path) -> None:
        """Remember where to look up ``templates/<task>_qwen.txt`` files.

        ``scripts.run_batch`` calls this once right after contract
        construction so the contract doesn't have to re-derive the dataset
        root from every observation.
        """
        self._data_root = Path(data_root) if data_root else None

    def set_runtime_context(self, observation: dict[str, Any]) -> None:
        """Route per-request context to the right sub-contract.

        On grounding tasks (``(dataset, task) in _QWEN_GROUNDING_TASKS``)
        we swap ``observation["goal"]`` to the Qwen-specific prompt and
        leave the system prompt untouched. On all other tasks we forward
        the observation to the DirectAnswer fallback so its task-aware
        ``_answer_kind`` dispatch + guided schema picks the right shape.
        """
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
            # Delegate to the DirectAnswer fallback so it can set its
            # own ``_current_task_name`` and pick the right answer_kind.
            self._fallback.set_runtime_context(observation)
            return

        goal = self._load_grounding_goal(
            dataset=self._current_task[0],
            task=self._current_task[1],
            surgery_type=self._surgery_type_from_observation(observation),
        )
        if goal:
            observation["goal"] = goal

    def _load_grounding_goal(
        self,
        *,
        dataset: str,
        task: str,
        surgery_type: str,
    ) -> str | None:
        """Load ``templates/<task>_<TEMPLATE_SUFFIX>.txt`` and fill placeholders.

        Returns ``None`` when the template file is missing — the contract
        then leaves the goal untouched so the agent falls back to the
        dataset's default template. This keeps the contract safe to mix
        into rollouts on tasks that don't yet ship a Qwen-specific variant.
        """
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

    def parse(
        self, response: LLMResponse,
    ) -> AgentStep | ParsedText | ActionParseError:
        # Non-grounding task in a dataset-wide sweep: hand the response off
        # to the standard DirectAnswer parse path so phase_recognition,
        # tool_detection, etc. get parsed with their task-aware schema.
        if not self._is_grounding_task():
            return self._fallback.parse(response)

        # Tool-mode grounding: VLLMGuidedContract already produced a
        # schema-valid ``{reasoning?, action_call:{action, params}}`` JSON
        # so we delegate the parse. Under xgrammar ``params.answer`` for
        # submit is already in the native bbox_2d frame (enforced by the
        # convention-aware ``submit_answer_schema``), so the resulting
        # ActionStep carries the grounding JSON as its payload.
        if self._tools_available:
            return self._tool_guided.parse(response)

        raw = response.content or ""
        text = _strip_thinking(raw)

        # Strip a possible code fence.
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 2:
                text = "\n".join(lines[1:])
                if text.endswith("```"):
                    text = text[: -len("```")]
                text = text.strip()

        payload: Any
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            match = _JSON_ARRAY_PATTERN.search(text)
            if match is None:
                return ActionParseError(
                    raw=raw,
                    reason=(
                        "Qwen grounding contract expected a JSON array of "
                        "{bbox_2d, label} objects, got non-JSON output."
                    ),
                )
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError as exc:
                return ActionParseError(
                    raw=raw,
                    reason=f"Qwen grounding JSON parse failed: {exc.msg}",
                )

        if not isinstance(payload, list):
            return ActionParseError(
                raw=raw,
                reason=(
                    "Qwen grounding contract expected a JSON array at the "
                    f"top level, got {type(payload).__name__}."
                ),
            )

        # Respect ``reasoning_mode``: when on, capture the Thinking model's
        # ``<think>`` prose so later analysis can read "why the model drew
        # this box"; when off, discard it (the raw text is still preserved
        # in ``raw_response`` for debugging). Non-thinking models produce
        # no reasoning block, so ``_extract_thinking`` returns None anyway.
        reasoning = _extract_thinking(raw) if self.reasoning_enabled() else None

        # Preserve raw Qwen shape verbatim — normalization happens at eval.
        return ParsedText(
            text=json.dumps(payload, ensure_ascii=False),
            reasoning=reasoning,
            raw=raw,
        )


class Qwen25VLGroundingContract(QwenGroundingContract):
    """Qwen2.5-VL native grounding (pixel coords of the resized image).

    Per the Qwen2.5-VL tech report (arXiv:2502.13923): "our model
    directly uses the actual dimensions of the input image to represent
    bounding boxes, points, and other spatial features." HF maintainers
    clarified this means **the resized image's absolute pixels**, not
    the original's. ``smart_resize`` factor is 28 (patch_size 14 ×
    merge_size 2).

    Same user-turn template as the Qwen3-VL contract
    (``<task>_qwen.txt``). The coordinate convention is inherited from
    the model's training distribution — telling it explicitly in the
    prompt doesn't change the output and risks confusing the model; our
    eval-time normalizer handles the pixel_resized → [0, 1] conversion
    based on ``COORD_CONVENTION`` alone.
    """

    COORD_CONVENTION = QWEN_PIXEL_RESIZED
    # TEMPLATE_SUFFIX inherited from QwenGroundingContract ("qwen")
    SMART_RESIZE_FACTOR = 28
    # Override: Qwen2.5-VL reads/writes pixel coords after smart_resize(28),
    # not the [0, 1000] frame Qwen3-VL uses.
    PERCEIVE_BBOX_CONVENTION = "qwen_pixel_resized"
