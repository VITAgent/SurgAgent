"""Claude (Anthropic) native grounding contract.

Anthropic's official vision docs
(https://platform.claude.com/docs/en/build-with-claude/vision)
explicitly document the coordinate frame Claude uses for bbox output:

  > "When asking Claude to output coordinates (points, bounding boxes,
     etc.), they will be expressed with respect to the resized/padded
     image and will need to be rescaled/translated accordingly
     client-side based on the original and resized dimensions."

  > "For Claude Opus 4.7: at most 2576 pixels on the long edge."
  > "For other models [Haiku 4.5 / Sonnet 4.6]: at most 1568 pixels
     on the long edge."
  > "Images are padded on the bottom and right corners to a multiple
     of 28 pixels."

So Claude Haiku 4.5 and Sonnet 4.6 output pixel coordinates relative
to a deterministic preprocessing that we can reproduce exactly in
:func:`benchmarks.grounding_normalization.claude_resize_dims`. This
contract mirrors the :class:`QwenGroundingContract` pattern: swap the
user-turn goal to a Claude-tuned template, stash ``CLAUDE_PIXEL_RESIZED``
into ``metadata.agent_config.bbox_convention``, and let the eval-time
normalizer undo the resize/pad math with client-side image I/O.

Non-grounding tasks (phase_recognition, tool_detection, etc.) in a
dataset-wide sweep fall through to the standard
:class:`~surgagent.agents.structured_output.anthropic.AnthropicDirectAnswerContract`
so our existing runs on those tasks don't need per-model branching.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from benchmarks.grounding_normalization import CLAUDE_PIXEL_RESIZED
from surgagent.agents.structured_output.anthropic import (
    AnthropicDirectAnswerContract,
    AnthropicStructuredContract,
)
from surgagent.agents.structured_output.base import (
    LLMResponse,
    ParsedText,
    StructuredOutputContract,
)
from surgagent.core.schema import ActionParseError, AgentStep, ToolSchema


_ANTHROPIC_GROUNDING_TASKS: set[tuple[str, str]] = {
    ("cholect50", "tool_localization"),
}


_JSON_ARRAY_PATTERN = re.compile(r"\[[\s\S]*\]", re.DOTALL)


class AnthropicGroundingContract(StructuredOutputContract):
    """Claude native grounding contract (Haiku 4.5 / Sonnet 4.6).

    Grounding mode: emits the Claude-specific template that matches the
    model's training convention (pixel coordinates of the resized/padded
    image). Non-grounding tasks fall through to
    :class:`AnthropicDirectAnswerContract`.
    """

    # Stamped into ``metadata.agent_config.bbox_convention`` so the eval
    # normalizer knows to apply the Claude-specific ``claude_resize_dims``
    # math when converting back to ``[0, 1]`` xywh.
    COORD_CONVENTION: str = CLAUDE_PIXEL_RESIZED

    # Template suffix: looks up ``templates/<task>_claude.txt``. The
    # Claude prompt mentions the pixel-resized convention explicitly so
    # the model outputs in its trained frame.
    TEMPLATE_SUFFIX: str = "claude"

    # Model-tier-dependent max image long edge. Override this per-agent
    # (e.g. via subclass) if Opus 4.7 is added later; the default matches
    # Haiku 4.5 / Sonnet 4.6 per Anthropic's docs.
    CLAUDE_MAX_LONG_EDGE: int = 1568

    # No smart_resize factor needed here — Claude's preprocessing is a
    # separate algorithm (cap + pad) handled by
    # ``benchmarks.grounding_normalization.claude_resize_dims``. Kept for
    # symmetry with the Qwen contract classes so ``run_batch`` can stamp
    # a single metadata field across all grounding models.
    SMART_RESIZE_FACTOR: int = 28
    # Perceive proposal coords land in the same pixel-of-resized frame
    # Claude emits natively. Uses ``CLAUDE_MAX_LONG_EDGE`` as the scale cap;
    # no pad is applied on emission because Claude's coords live in the
    # resized content region, not the padded canvas, per Anthropic's docs.
    PERCEIVE_BBOX_CONVENTION: str = "claude_pixel_resized"

    def __init__(self) -> None:
        super().__init__()
        self._data_root: Path | None = None
        self._current_task: tuple[str, str] | None = None
        self._fallback: AnthropicDirectAnswerContract = AnthropicDirectAnswerContract()
        # Tool-mode delegate. Anthropic's native tool_use mechanism
        # (``AnthropicStructuredContract``) provides the same schema-level
        # ``{reasoning?, action_call}`` enforcement VLLMGuidedContract gives
        # vLLM. Submit's ``params.answer`` schema is convention-aware, so in
        # grounding mode Claude emits ``[{bbox_2d, label}]`` in its native
        # pixel-of-resized frame — paste-compatible with perceive output.
        self._tool_guided: AnthropicStructuredContract = AnthropicStructuredContract()
        self._tools_available: bool = False

    def _is_grounding_task(self) -> bool:
        if self._current_task is None:
            return True
        return self._current_task in _ANTHROPIC_GROUNDING_TASKS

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
                # Claude native tool_use with schema-enforced
                # ``{reasoning?, action_call}`` envelope + convention-aware
                # submit answer (``[{bbox_2d, label}]`` in pixel-of-resized).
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

        # Tool-mode grounding: delegate to AnthropicStructuredContract —
        # Claude's native tool_use already produced a schema-valid envelope
        # with the submit answer in native pixel-of-resized format.
        if self._tools_available:
            return self._tool_guided.parse(response)

        raw = response.content or ""
        text = raw.strip()

        # Strip a possible code fence. Claude occasionally wraps JSON in
        # a ```json fence despite instructions.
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
                        "Claude grounding contract expected a JSON array of "
                        "{bbox_2d, label} objects, got non-JSON output."
                    ),
                )
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError as exc:
                return ActionParseError(
                    raw=raw,
                    reason=f"Claude grounding JSON parse failed: {exc.msg}",
                )

        if isinstance(payload, dict):
            payload = [payload]
        if not isinstance(payload, list):
            return ActionParseError(
                raw=raw,
                reason=(
                    "Claude grounding contract expected a JSON array at "
                    f"the top level, got {type(payload).__name__}."
                ),
            )

        # Preserve raw Claude shape verbatim — resize/pad normalization
        # happens in eval via ``_normalize_from_claude_pixel_resized``.
        return ParsedText(
            text=json.dumps(payload, ensure_ascii=False),
            reasoning=None,
            raw=raw,
        )

    # ------------------------------------------------------------------
    # Template rendering (shape shared with QwenGroundingContract)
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
