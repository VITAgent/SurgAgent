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
    raw : Any
        Original response object (useful for debugging; not required).
    """

    content: str | None = None
    tool_calls: list[Any] | None = None
    raw: Any = field(default=None, repr=False)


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

        Identity / no-domain-expertise framing lives in
        :attr:`BaseAgent.DEFAULT_SYSTEM_PROMPT` (always-on, not gated by
        this flag). This preamble adds, when enabled:

        1. ``Think step by step`` as umbrella verb.
        2. A 4-step plan loop (Decompose → Self-evaluate → Name the gap
           → Solicit it) operationalising the deliberate planning the
           default prompt's identity framing asks for. The loop's
           "Decompose" step gives concrete sub-question shapes per task
           strategy (label-set / rubric / grounding); "Self-evaluate"
           treats "I think I see X" as insufficient, countering 8B-VLM
           overconfidence; "Solicit it" anchors tool choice to the
           specific gap rather than reflexive use.

        Step 4 mentions retrieve even though C0 / C1 have no retrieve
        tool registered; this is intentionally tolerated — the model
        also sees the actual ``available_tools`` list in every obs and
        the contract's xgrammar schema, both of which are
        condition-aware and override any prompt-side mention.
        """
        if not self._enable_cot_prompt:
            return ""
        return (
            "Think step by step before each action by working through this "
            "plan loop:\n\n"
            "1. Decompose: using general reasoning, list the sub-questions "
            "you need to answer to complete the task. For a label-set task "
            "this is one yes/no per candidate label; for a rubric task "
            "(e.g. CVS) it is one score per criterion; for grounding it "
            "is one bbox per object in the label space.\n\n"
            "2. Self-evaluate: for each sub-question, separate what general "
            "reasoning alone can tell you from what requires domain-specific "
            "evidence. Treat \"I think I see X\" or \"this looks like X\" "
            "as insufficient — you do not have the surgical training to "
            "make that call alone.\n\n"
            "3. Name the gap: if a sub-question lacks sufficient evidence, "
            "describe specifically what would close it — a sharper view of "
            "a particular frame region, a textbook criterion or definition "
            "you don't already know, an anatomical or procedure-step "
            "reference, etc.\n\n"
            "4. Solicit it: pick the tool whose output most efficiently "
            "fills the largest remaining gap (perceive for visual evidence "
            "on a specific frame, retrieve for surgical / anatomical / "
            "procedural knowledge from the knowledge base). If no "
            "significant gap remains, submit your answer. Prefer tools "
            "over guessing from the visual evidence alone.\n\n"
        )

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
