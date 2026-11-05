"""
QwenNativeToolsContract — Qwen native tool calling over vLLM.

Declares the environment's tools through the API ``tools`` parameter and reads
the model's action from ``message.tool_calls``, instead of describing tools as
system-prompt text and constraining a JSON blob out of ``message.content``.
This keeps the exchange in the shapes Qwen's own chat template renders:

    request:   tools=[{"type": "function", "function": {...}}, ...]
               → template writes the tool catalogue into the system turn
    response:  model emits <tool_call>{"name":…,"arguments":{…}}</tool_call>
               → vLLM's hermes parser returns message.tool_calls
    results:   {"role": "tool", "tool_call_id": …, "content": …}
               → template renders <tool_response>…</tool_response>
    thinking:  model emits <think>…</think> before the call
               → vLLM's qwen3 reasoning parser returns message.reasoning_content

Reasoning drives the action
---------------------------
Qwen3-VL-Thinking is trained to think before it acts, and the ``<think>`` block
is generated before the ``<tool_call>`` — so the rationale genuinely conditions
which tool is chosen, and (unlike an OpenAI reasoning model) the full trace is
visible. That is why the rationale is read from ``reasoning_content`` and never
from ``content``: the reasoning parser has already moved the thinking out of
content, so content holds only stray text.

Required server flags
---------------------
The parsers are server-side. Without them vLLM returns the raw
``<tool_call>`` / ``<think>`` text and populates neither field::

    vllm serve Qwen/Qwen3-VL-32B-Thinking \\
        --enable-auto-tool-choice \\
        --tool-call-parser hermes \\
        --reasoning-parser deepseek_r1

``deepseek_r1``, not ``qwen3``: this model's chat template pre-fills the
opening ``<think>`` tag in the generation prompt, so the raw output carries
only the closing ``</think>``. vLLM's qwen3 parser requires both tags (its
own docstring: "it needs both start and end tokens") and left the thinking
prose in ``content`` on every step of the first C1 run; deepseek_r1's base
implementation handles the end-token-only case ("for models that may not
generate start token, assume the reasoning content is always at the start").

Verified against the model's own chat template (it renders ``tools``, emits
``<tool_call>``, wraps ``role:"tool"`` in ``<tool_response>``) and against
vLLM 0.11.0, where both parsers are registered under exactly these names and
the response field is ``reasoning_content``.

Not guided decoding
-------------------
``VLLMGuidedContract`` constrains the output with ``guided_json``. That is
mutually exclusive with the native tool parser — and it is what suppressed the
Thinking model's ``<think>`` in the first place, forcing a reasoning JSON field
plus the frequency-penalty / maxLength / retry workarounds around it. This
contract sends no ``extra_body``, so the model reasons and calls the way it was
trained to.

Exactly one call per step
-------------------------
The environment consumes one action per step, so requests set
``parallel_tool_calls: false`` and let the model choose with
``tool_choice: "auto"``. When the env narrows ``available_tools`` to a single
tool (the force-submit window), the contract pins it with a named
``tool_choice`` — the API-level equivalent of the guided path's schema
narrowing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from benchmarks.grounding_normalization import QWEN_NORMALIZED_1000
from surgagent.agents.structured_output.base import LLMResponse, StructuredOutputContract
from surgagent.core.schema import ActionCall, ActionParseError, AgentStep, ToolSchema


def _normalize_tool_call(call: Any) -> dict[str, Any]:
    """Accept a serialized dict or an SDK-like object and return dict form."""
    if isinstance(call, dict):
        return call
    function = getattr(call, "function", None)
    return {
        "id": getattr(call, "id", None),
        "type": getattr(call, "type", "function"),
        "function": {
            "name": getattr(function, "name", None),
            "arguments": getattr(function, "arguments", None),
        },
    }


def _replayable_tool_call(call: Any) -> dict[str, Any]:
    """A tool_call safe to send back in conversation history.

    vLLM re-parses every historical assistant tool_call's ``arguments`` with
    ``json.loads`` (chat_utils._postprocess_messages) and rejects the whole
    request with a 400 if any is not valid JSON. A Thinking model occasionally
    emits a malformed ``<tool_call>`` — which our parse() already flags, sending
    the turn to repair — but replaying that call verbatim would 400 the retry
    and crash the run. So coerce a non-JSON arguments string to "{}" for the
    replayed copy; the original stays in StepRecord.raw_response for analysis.
    """
    normalized = _normalize_tool_call(call)
    function = normalized.get("function") or {}
    arguments = function.get("arguments")
    if isinstance(arguments, str) and arguments:
        try:
            json.loads(arguments)
        except (json.JSONDecodeError, ValueError):
            function = {**function, "arguments": "{}"}
            normalized = {**normalized, "function": function}
    return normalized


class QwenNativeToolsContract(StructuredOutputContract):
    """Native ``<tool_call>`` tool calling for Qwen served by vLLM.

    System prompt: no tool block — names, descriptions, and parameter schemas
    travel in the ``tools`` request parameter, and no reason-first instruction
    either: a Thinking model always produces a ``<think>`` block, so asking it
    to also narrate in ``content`` would add a second, redundant rationale
    outside the reasoning channel.

    Request kwargs: ``tools``, ``tool_choice`` (``"auto"``, or a named tool in
    the force-submit window), ``parallel_tool_calls: false``. No ``extra_body``.

    Parse: exactly one entry of ``response.tool_calls`` becomes the
    :class:`ActionCall` (call id preserved for result pairing); the rationale
    comes from ``response.reasoning_content``.
    """

    # ── Native-frame localization (same pipeline as QwenGroundingContract) ──
    # Qwen3-VL emits box coordinates as [0, 1000] xyxy integers (``bbox_2d``)
    # — that is the frame it was trained to write in. The first native sweep
    # instead asked for [0, 1] xywh floats through the default submit schema,
    # and the model could not estimate in that frame: the only 3 of 20
    # localization episodes to clear IoU 0.5 had copied a perceive bbox
    # verbatim (5-6 decimal places), while every self-written coordinate was
    # a round guess like 0.3, and none scored. On the same 10 debug frames
    # the grounding contract averaged 0.284 IoU vs 0.117 here.
    #
    # These attributes opt this contract into the existing machinery:
    # * BatchRunner copies PERCEIVE_BBOX_CONVENTION / SMART_RESIZE_FACTOR onto
    #   the env, so perceive reports proposals as ``bbox_2d`` in the same
    #   frame and SubmitTool's task-aware schema switches localization
    #   answers to ``[{bbox_2d, label}]`` (submit_answer_schema).
    # * scripts.run_batch stamps COORD_CONVENTION into
    #   ``agent_config.bbox_convention`` so eval rewrites predictions back to
    #   [0, 1] xywh before the IoU metric (grounding_normalization).
    COORD_CONVENTION: str = QWEN_NORMALIZED_1000
    PERCEIVE_BBOX_CONVENTION: str = "normalized_1000"
    SMART_RESIZE_FACTOR: int = 32  # Qwen3-VL: patch 16 x merge 2
    # Goal-template override suffix: ``templates/<task>_qwen_native.txt``.
    # The dataset default templates describe the answer in [0, 1] xywh, which
    # would contradict the bbox_2d submit schema above; a task ships a
    # ``_qwen_native`` variant to keep prompt and schema telling one story.
    TEMPLATE_SUFFIX: str = "qwen_native"

    def __init__(self) -> None:
        super().__init__()
        self._data_root: Path | None = None

    def system_prompt_suffix(self, _tools: list[ToolSchema]) -> str:
        return self.cot_preamble()

    # ------------------------------------------------------------------
    # Goal-template override (native coordinate frame)
    # ------------------------------------------------------------------

    def set_data_root(self, data_root: str | Path) -> None:
        """Where ``templates/<task>_{TEMPLATE_SUFFIX}.txt`` files live.

        ``scripts.run_batch`` injects this once after construction, exactly
        as it does for the grounding contracts.
        """
        self._data_root = Path(data_root) if data_root else None

    def set_runtime_context(self, observation: dict[str, Any]) -> None:
        """Swap the goal for tasks that ship a ``_qwen_native`` template.

        Gate is file existence alone: a task whose dataset ships
        ``templates/<task>_qwen_native.txt`` gets that goal; everything else
        keeps the dataset default. Missing file, missing data root, or a
        turn without dataset/task metadata all leave the observation
        untouched.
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
        if not dataset or not task:
            return
        goal = self._load_native_goal(
            dataset=dataset,
            task=task,
            surgery_type=self._surgery_type_from_observation(observation),
        )
        if goal:
            observation["goal"] = goal

    def _load_native_goal(
        self, *, dataset: str, task: str, surgery_type: str
    ) -> str | None:
        """Load ``templates/<task>_{TEMPLATE_SUFFIX}.txt`` and fill placeholders."""
        if self._data_root is None:
            return None
        tmpl_path = (
            self._data_root / dataset / "templates"
            / f"{task}_{self.TEMPLATE_SUFFIX}.txt"
        )
        if not tmpl_path.is_file():
            return None
        try:
            tmpl = tmpl_path.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        labels_path = self._data_root / dataset / "labels" / f"{task}.txt"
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

    def request_kwargs(self, tools: list[ToolSchema]) -> dict[str, Any]:
        if not tools:
            return {}
        kwargs: dict[str, Any] = {
            "tools": [t.to_openai_function() for t in tools],
            "parallel_tool_calls": False,
        }
        if len(tools) == 1:
            # Force-submit window: pin the only tool.
            kwargs["tool_choice"] = {
                "type": "function",
                "function": {"name": tools[0].name},
            }
        else:
            kwargs["tool_choice"] = "auto"
        return kwargs

    def parse(self, response: LLMResponse) -> AgentStep | ActionParseError:
        calls = response.tool_calls or []
        if not calls:
            # No tool call has two very different causes that look identical
            # here, so finish_reason decides which one to report. A Thinking
            # model's <think> block can consume the whole token budget before
            # the <tool_call> is reached (p95 of observed reasoning is ~3.1k
            # tokens); calling that a refusal sends a repair prompt that asks
            # for the one thing the model already tried to do.
            if response.truncated:
                return ActionParseError(
                    raw=response.content or "",
                    reason=(
                        "Generation hit the token budget before a tool call was emitted "
                        "(finish_reason=length)."
                    ),
                )
            return ActionParseError(
                raw=response.content or "",
                reason=(
                    "Model answered in prose instead of calling a tool; every "
                    "step must be expressed as exactly one tool call (submit "
                    "included)."
                ),
            )
        if len(calls) > 1:
            names = [
                (_normalize_tool_call(c).get("function") or {}).get("name")
                for c in calls
            ]
            return ActionParseError(
                raw=json.dumps(names, ensure_ascii=True),
                reason=f"Expected exactly one tool call, got {len(calls)}.",
            )

        call = _normalize_tool_call(calls[0])
        raw = json.dumps(call, ensure_ascii=True)
        function = call.get("function") or {}
        name = function.get("name")
        if not isinstance(name, str) or not name:
            return ActionParseError(
                raw=raw, reason="Tool call is missing a function name."
            )

        arguments = function.get("arguments")
        if arguments in (None, ""):
            params: Any = {}
        else:
            try:
                params = json.loads(arguments)
            except (json.JSONDecodeError, TypeError):
                return ActionParseError(
                    raw=raw,
                    reason=f"Tool call arguments for '{name}' are not valid JSON.",
                )
        if not isinstance(params, dict):
            return ActionParseError(
                raw=raw,
                reason=f"Tool call arguments for '{name}' must be a JSON object.",
            )

        action = ActionCall(
            action=name, params=params, raw=raw, call_id=call.get("id")
        )
        return AgentStep(
            reasoning=self._reasoning_text(response) if self.reasoning_enabled() else None,
            action_call=action,
            raw=raw,
        )

    def _reasoning_text(self, response: LLMResponse) -> str | None:
        """The native ``<think>`` block, as split out by the reasoning parser.

        Deliberately does not fall back to ``content``: with
        ``--reasoning-parser qwen3`` the thinking is always moved out of
        content, so an empty ``reasoning_content`` means the parser did not
        run. Surfacing that as "no reasoning" is more honest than substituting
        whatever unrelated text happens to sit in content.
        """
        reasoning = response.reasoning_content
        if isinstance(reasoning, str):
            return reasoning.strip() or None
        return None

    # Substring of the truncation ActionParseError reason, used to pick the
    # matching repair. Kept as a marker rather than re-plumbing the response
    # into repair_prompt, whose signature is the error string only.
    _TRUNCATION_MARKER = "finish_reason=length"

    def repair_prompt(self, error: str) -> str:
        if self._TRUNCATION_MARKER in error:
            # Asking a truncated turn to "call a tool" repeats the failure: it
            # was already trying to. Ask it to spend the budget differently.
            return (
                "Your previous response was cut off before you finished: it ran out "
                "of output tokens while thinking. Keep your reasoning short this "
                "time and emit the tool call immediately — one tool call, arguments "
                "matching its parameter schema, no prose."
            )
        return (
            f"Your previous response was rejected: {error} "
            "Answer by calling exactly one of the provided tools, with "
            "arguments matching its parameter schema — prose alone is not "
            "read. This is a formatting requirement, not a push to gather "
            "more evidence: if you already have your answer, submit is one of "
            "those tools and calling it now is the right move."
        )

    # ------------------------------------------------------------------
    # Conversation assembly
    # ------------------------------------------------------------------

    def carries_tool_results_natively(self) -> bool:
        return True

    def tool_result_message(self, result_text: str, call_id: str | None) -> dict[str, Any]:
        return {"role": "tool", "tool_call_id": call_id, "content": result_text}

    def assistant_message(self, response: LLMResponse) -> dict[str, Any]:
        """Record the model turn with its tool_calls preserved.

        The thinking block is deliberately not replayed: Qwen drops historical
        thinking in multi-turn chats, and carrying it would both diverge from
        that trained shape and grow the prompt with superseded reasoning every
        step. The rationale is still recorded on ``StepRecord.reasoning``.
        """
        calls = response.tool_calls
        if not calls:
            return {"role": "assistant", "content": response.content or ""}
        return {
            "role": "assistant",
            "content": response.content,
            # Replay-safe: vLLM json.loads every historical arguments string and
            # 400s the request if one is malformed, so a bad call is coerced to
            # valid-but-empty here rather than crashing the next turn.
            "tool_calls": [_replayable_tool_call(c) for c in calls],
        }

    def repair_messages(self, response: LLMResponse, error: str) -> list[dict[str, Any]]:
        """Deliver a rejection so the recorded turn stays protocol-legal.

        Once an assistant turn carrying tool_calls is in the history, every
        call must be answered by a tool message before anything else — so the
        rejection travels as the result of each recorded call. A turn with no
        calls can take a plain user correction.
        """
        assistant = self.assistant_message(response)
        calls = assistant.get("tool_calls") or []
        if not calls:
            return [assistant, {"role": "user", "content": self.repair_prompt(error)}]
        repair = self.repair_prompt(error)
        return [
            assistant,
            *(
                {"role": "tool", "tool_call_id": call.get("id"), "content": repair}
                for call in calls
            ),
        ]
