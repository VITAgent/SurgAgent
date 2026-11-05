"""
StructuredOutputContract — the atomic unit of model-specific output handling.

A StructuredOutputContract bundles the response-format pieces that must stay
consistent together:

    1. system_prompt_suffix()  — output instructions and optional tool text
    2. request_kwargs()        — extra API params (response_format, guided_json, …)
    3. parse()                 — how to interpret the model response
    4. repair_prompt()         — how to request a corrected retry

Swapping a StructuredOutputContract atomically changes all of those pieces,
preventing mismatches such as a JSON-text prompt paired with a direct-answer
retry prompt.

Adding a new model/backend mode means writing one new contract subclass — no
changes to BaseAgent or the environment.
"""

from __future__ import annotations

import json
import re

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from surgagent.core.schema import ActionParseError, AgentStep, ToolSchema


@dataclass
class LLMResponse:
    """Normalised response from any LLM backend.

    Wraps the raw response so ``StructuredOutputContract.parse()`` has a consistent
    interface regardless of whether the backend is OpenAI, vLLM, or
    HuggingFace.

    Attributes
    ----------
    content : str | None
        ``message.content`` — the text or JSON string output.
    tool_calls : list | None
        ``message.tool_calls`` — populated for native function calling only.
    reasoning_content : str | None
        ``message.reasoning_content`` — the model's native thinking trace, as
        separated by a vLLM reasoning parser (e.g. ``--reasoning-parser qwen3``
        lifting a Qwen ``<think>…</think>`` block out of the content). Being
        generated before the tool call, it genuinely conditions the action.
        ``None`` on backends that surface no reasoning channel.
    finish_reason : str | None
        ``choices[0].finish_reason`` — why generation stopped. ``"length"``
        means the output hit ``max_tokens`` and was cut off mid-sentence, which
        looks identical to a refusal at the ``content``/``tool_calls`` level:
        both arrive with no tool call. Contracts use it to tell "did not finish"
        apart from "would not act", so the repair prompt can address the actual
        failure. ``None`` when the backend does not report it.
    logprobs : list | None
        Per-generated-token logprobs in tau2-uq-artifacts shape
        (``[{"token_idx","token","chosen_logprob","chosen_prob","topk_tokens",
        "topk_logprobs","topk_entropy","topk_mass"}, ...]``) when requested;
        ``None`` otherwise.
    raw : Any
        Original response object (useful for debugging; not required).
    """

    content: str | None = None
    tool_calls: list[Any] | None = None
    reasoning_content: str | None = None
    finish_reason: str | None = None
    logprobs: list[dict[str, Any]] | None = None
    raw: Any = field(default=None, repr=False)

    @property
    def truncated(self) -> bool:
        """Whether generation was cut off by the token budget."""
        return self.finish_reason == "length"


@dataclass
class ParsedText:
    """Structured plain-text output from a no-tool contract."""

    text: str
    reasoning: str | None = None
    raw: str = ""


def extract_step_reasoning(raw: str) -> str | None:
    """Extract optional step-level reasoning from raw model output."""
    line_match = re.search(r"^\s*Reasoning:\s*(.+)$", raw, flags=re.IGNORECASE | re.MULTILINE)
    if line_match:
        reasoning = line_match.group(1).strip()
        if reasoning:
            return reasoning

    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()

    obj = re.search(r"\{[\s\S]*\}", text)
    if not obj:
        return None

    try:
        data = json.loads(obj.group())
    except json.JSONDecodeError:
        marker = json.dumps("reasoning")
        marker_idx = text.find(marker)
        if marker_idx < 0:
            return None
        colon_idx = text.find(":", marker_idx + len(marker))
        if colon_idx < 0:
            return None
        value_text = text[colon_idx + 1 :].lstrip()
        try:
            reasoning, _ = json.JSONDecoder().raw_decode(value_text)
        except json.JSONDecodeError:
            return None
        if isinstance(reasoning, str):
            reasoning = reasoning.strip()
            return reasoning or None
        return None

    reasoning = data.get("reasoning")
    if isinstance(reasoning, str):
        reasoning = reasoning.strip()
        return reasoning or None
    return None


class StructuredOutputContract(ABC):
    """Abstract base for model-specific structured output handling.

    Subclass and implement ``parse()``.  Override ``system_prompt_suffix()``
    and ``request_kwargs()`` as needed for the target API or output mode.

    Examples
    --------
    ::

        # Default text-based JSON parsing (tool-calling mode)
        agent = OpenAIAgent(config={...}, contract=TextJSONContract())

        # Direct plain-text answering (no-tool mode)
        agent = OpenAIAgent(config={...}, contract=DirectAnswerContract())

        # OpenAI structured output (response_format JSON schema)
        agent = OpenAIAgent(config={...}, contract=OpenAIStructuredContract())

        # vLLM token-level constrained decoding
        agent = VLLMAgent(config={...}, contract=VLLMGuidedContract())
    """

    def __init__(self) -> None:
        self._reasoning_mode = "off"
        self._enable_cot_prompt = False

    def set_reasoning_mode(self, mode: str) -> None:
        if mode not in {"on", "off"}:
            raise ValueError(
                f"Unsupported reasoning_mode {mode!r}. Expected one of: 'on', 'off'."
            )
        self._reasoning_mode = mode

    def reasoning_enabled(self) -> bool:
        return self._reasoning_mode == "on"

    def set_enable_cot_prompt(self, flag: bool) -> None:
        """Toggle the contract-agnostic chain-of-thought preamble.

        When enabled, ``cot_preamble()`` returns a structured "Observation
        → Assessment → Decision" instruction that subclasses prepend to
        their ``system_prompt_suffix`` output. Models without native CoT
        training (Qwen3-VL-Instruct, Qwen2.5-VL, InternVL2.5) get a
        consistent thinking guide; CoT-trained models (Thinking variants)
        receive a redundant but harmless reminder.

        Subclasses that delegate to inner contracts (e.g.
        ``QwenGroundingContract`` → ``VLLMGuidedContract``) must override
        this method to propagate the flag.
        """
        self._enable_cot_prompt = bool(flag)

    def cot_prompt_enabled(self) -> bool:
        return self._enable_cot_prompt

    def cot_preamble(self) -> str:
        """Optional reasoning-style preamble prepended to system prompts.

        Returns the CoT instruction string when ``set_enable_cot_prompt(True)``
        was called, empty otherwise. Each contract's ``system_prompt_suffix``
        should prepend ``self.cot_preamble()`` to its own body so the agent
        receives this guide regardless of which backend or contract is active.

        Identity / no-domain-expertise framing, the answer constraints, and
        the gap-typed tool policy all live in
        :attr:`BaseAgent.DEFAULT_SYSTEM_PROMPT` (always-on, not gated by this
        flag). This preamble used to add a 4-step numbered plan loop
        (Decompose → Self-evaluate → Name the gap → Decide); that was removed
        because a Thinking model decomposes in its native ``<think>`` block and
        both Anthropic and OpenAI advise against imposing a hand-written
        numbered plan on a reasoning model — and the model reproduced the
        scaffold verbatim into its reply, which was rejected as prose. What
        remains is a single reflect-before-acting nudge, the one piece of
        guidance a reasoning model still benefits from between tool calls.
        """
        if not self._enable_cot_prompt:
            return ""
        # A Thinking model already decomposes in its native <think> block, and
        # both Anthropic and OpenAI advise against imposing a hand-written
        # numbered plan on such a model ("prefer general instructions over
        # prescriptive steps"; "avoid chain-of-thought prompts … unnecessary").
        # The goal, the answer constraints, and the gap-typed tool policy live
        # in the always-on system prompt; this reinforces only the one thing a
        # reasoning model still benefits from being told — reflect on a tool
        # result before acting again — without a numbered scaffold that the
        # model otherwise reproduced verbatim into its reply.
        # The second sentence this used to carry ("After any tool result,
        # re-check what is still missing before your next move") is gone: it is
        # word-for-word the job of the ON EVERY LATER STEP paragraph in
        # DEFAULT_SYSTEM_PROMPT, and in no-tool mode it is simply false — there
        # are no tool results. What is left is kept rather than dropped because
        # this preamble is the ONLY reasoning instruction the direct-answer
        # (no-tool, C0) path gets: DEFAULT_NO_TOOL_SYSTEM_PROMPT is role-only by
        # design. Deleting it would silently change the Stage-I leaderboard
        # setting, not just the agent one.
        return "Think the problem through fully before answering."

    def system_prompt_suffix(self, tools: list[ToolSchema]) -> str:
        """Text appended to the base system prompt.

        Should include tool descriptions and any output-format instructions
        the model needs in order to produce parseable output.

        Return an empty string for native function calling modes where the
        API handles tool descriptions independently.

        Subclasses overriding this MUST prepend ``self.cot_preamble()`` to
        their returned body so the optional CoT preamble takes effect.
        """
        return self.cot_preamble()

    def set_runtime_context(self, observation: dict[str, Any]) -> None:
        """Update per-request context used for prompting/parsing.

        Contracts that need task-aware behavior can override this to inspect
        the current observation (for example ``context.task`` in no-tool mode).
        """
        return None

    def request_kwargs(self, tools: list[ToolSchema]) -> dict[str, Any]:
        """Extra keyword arguments injected into the LLM API call.

        Examples: ``response_format``, ``tools`` + ``tool_choice``,
        ``extra_body`` (vLLM guided decoding).
        """
        return {}

    def repair_prompt(self, error: str) -> str:
        """User message appended after a parse failure to request a retry."""
        return f"Parse error: {error}. Please correct your response."

    # ------------------------------------------------------------------
    # Conversation assembly
    #
    # Text-protocol contracts keep the defaults: the model turn is flattened
    # to plain text and tool output is rendered into the next user message.
    # Native tool-calling contracts override these so the exchange keeps the
    # provider's own shapes (assistant tool_calls, dedicated result messages).
    # ------------------------------------------------------------------

    def carries_tool_results_natively(self) -> bool:
        """Whether tool results travel as protocol messages, not user text.

        ``False`` (the default) means the agent renders the last tool output
        into the next user message. ``True`` means the contract supplies
        :meth:`tool_result_message` and the agent emits a dedicated result
        message paired to the call id instead.
        """
        return False

    def tool_result_message(self, result_text: str, call_id: str | None) -> dict[str, Any]:
        """Protocol message returning one tool result to the model.

        Only meaningful when :meth:`carries_tool_results_natively` is ``True``.
        """
        raise NotImplementedError(
            "tool_result_message is only available on native tool-calling contracts."
        )

    def assistant_message(self, response: LLMResponse) -> dict[str, Any]:
        """Conversation entry recording the model's turn.

        Default: flatten to a plain-text assistant message. Native
        tool-calling contracts override this to preserve the provider's
        tool-call fields, so on later turns the model sees its own calls in
        the same shape it emitted them.
        """
        return {"role": "assistant", "content": response.content or ""}

    def repair_messages(self, response: LLMResponse, error: str) -> list[dict[str, Any]]:
        """Messages appended after a parse failure to request a retry.

        Default: record the failed turn, then ask for a correction in a user
        message. Native tool-calling contracts override this because a
        recorded tool call must be answered by a matching tool-result message
        before anything else.
        """
        return [
            self.assistant_message(response),
            {"role": "user", "content": self.repair_prompt(error)},
        ]

    def returns_text_response(self) -> bool:
        """Whether successful parses should be treated as plain-text output."""
        return False

    @abstractmethod
    def parse(self, response: LLMResponse) -> AgentStep | ParsedText | ActionParseError:
        """Convert an LLM response to structured output.

        Parameters
        ----------
        response:
            Normalised response from any backend.

        Returns
        -------
        AgentStep | ParsedText | ActionParseError
        """
