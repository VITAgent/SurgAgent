"""
Abstract base class for SurgAgentGym agents.

An *agent* wraps an LLM (or any decision-making policy) and exposes a single
:meth:`act` method that takes an observation and returns either a structured
tool action or a parsed plain-text answer, depending on the active mode.

Concrete implementations
------------------------
* :class:`~surgagent.agents.openai_agent.OpenAIAgent` – OpenAI Chat Completions
  API (also compatible with Azure OpenAI and any OpenAI-compatible endpoint).
* :class:`~surgagent.agents.vllm_agent.VLLMAgent` – vLLM online serving via its
  OpenAI-compatible REST API.
* :class:`~surgagent.agents.hf_agent.HFAgent` – HuggingFace ``transformers``
  pipeline running locally.

Agent configuration
-------------------
All agents accept a ``config`` dict at construction time.  Common keys:

.. code-block:: python

    config = {
        "model": "gpt-4o",          # model name / path
        "temperature": 0.0,
        "max_tokens": 1024,
        "n_retries": 3,             # retries on parse failure
        "no_tool": False,           # direct-answer mode for no-tool envs
        "reasoning_mode": "off",    # "on" includes step-level reasoning when supported
        "prompt_caching": False,    # provider-specific prompt caching options
        "system_prompt": "...",     # override the default system prompt
    }
"""

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from surgagent.agents.structured_output.base import LLMResponse, ParsedText, StructuredOutputContract
from surgagent.agents.structured_output.text import DirectAnswerContract, TextJSONContract
from surgagent.core.schema import ActionCall, AgentStep, ToolSchema
from surgagent.utils.pricing import estimate_usage_cost


@dataclass
class AgentResponse:
    """Structured output of a single :meth:`BaseAgent.act` call.

    Wraps either a structured :class:`~surgagent.core.schema.ActionCall` or a
    parsed plain-text response, plus LLM metadata.

    Attributes
    ----------
    step : AgentStep | None
        Step-level model output. Wraps the optional rationale and the parsed
        structured action. ``None`` in no-tool direct-answer mode or on parse
        failure.
    parsed_text : str
        Parsed plain-text output for no-tool mode. Empty in tool-calling mode.
    usage : dict
        Token usage statistics (prompt / completion / total tokens).
    raw_request : list[dict[str, Any]]
        Raw request payload sent to the model for this step.
    error : str
        Non-empty if parsing failed after all retries.
    reasoning_text : str | None
        Optional reasoning for no-tool text responses.
    parsed_ok : bool
        ``True`` when a no-tool response was parsed successfully, even if the
        normalized answer text is the empty string.
    """

    step: AgentStep | None = None
    parsed_text: str = ""
    raw_response: str = ""
    # Store the exact request payload for this step so logging can preserve
    # both the normalized agent decision and the original model interaction.
    raw_request: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    cost: dict[str, float] = field(default_factory=dict)
    error: str = ""
    reasoning_text: str | None = None
    parsed_ok: bool = False

    # ------------------------------------------------------------------
    # Convenience helpers for structured-action and plain-text modes.
    # ------------------------------------------------------------------

    @property
    def action(self) -> str | None:
        return self.action_call.action if self.action_call else None

    @property
    def action_call(self) -> ActionCall | None:
        return self.step.action_call if self.step else None

    @property
    def reasoning(self) -> str | None:
        if self.step:
            return self.step.reasoning
        return self.reasoning_text

    @property
    def env_action(self) -> str:
        """String payload to pass into ``env.step()``."""
        if self.action_call is not None:
            return self.action_call.action
        return self.parsed_text

    @property
    def params(self) -> dict[str, Any]:
        return self.action_call.params if self.action_call else {}

    @property
    def raw(self) -> str:
        if self.raw_response:
            return self.raw_response
        return self.action_call.raw if self.action_call else ""

    @property
    def is_error(self) -> bool:
        if self.error:
            return True
        if self.action_call is not None:
            return False
        return not self.parsed_ok

    @property
    def is_text_response(self) -> bool:
        """``True`` when the response carries parsed plain text instead of an action."""
        return self.action_call is None and self.parsed_ok


class BaseAgent(ABC):
    """Abstract agent base class.

    Subclasses must implement:
    * :meth:`_call_llm` – make one LLM request and return the raw response
      string and token usage.
    * (optionally) :meth:`_build_system_prompt` – return the system prompt
      string given available tools.

    Parameters
    ----------
    config : dict
        Agent configuration (model, temperature, …).
    """

    # Kept for backward compat — used by TextJSONContract and by custom system
    # prompts that embed ``{ACTION_FORMAT}``.
    ACTION_FORMAT = (
        # Keep rationale outside the JSON action object. This preserves a small
        # constrained action schema while still allowing optional step-level CoT.
        "First, optionally give a brief rationale for the next action using the format:\n"
        "  Reasoning: <brief rationale>\n"
        "Then respond with ONLY one JSON object in this exact format:\n"
        '  {"action": "<tool_name>", "params": {<key>: <value>, ...}}\n'
        'If you include a reasoning line, keep it short and focused on why the next action is appropriate.\n'
        "Do not include any text after the JSON object."
    )

    DEFAULT_SYSTEM_PROMPT = (
        "You are a research-style reasoning agent operating in a tool-using "
        "environment. You do NOT have specialized surgical or anatomical "
        "knowledge — you have general reasoning ability plus tools that "
        "can supply the visual evidence and domain knowledge you lack. "
        "Your goal is to answer the current question as accurately and "
        "reliably as possible by planning deliberately around what you "
        "don't know rather than performing expertise you don't have. Use "
        "the available tools to gather relevant evidence when the answer "
        "is uncertain, incomplete, hard to localize, or requires "
        "verification of a domain criterion or definition. Prefer tool "
        "use over unsupported guessing when key evidence is missing. "
        "Avoid redundant tool calls when earlier tool results already "
        "provide sufficient evidence. At the beginning of an episode, "
        "if the answer is not directly obvious from the observation, "
        "prefer gathering evidence with the available tools before "
        "submitting. Do not invent tool names, parameters, observations, "
        "or evidence. Only choose actions from the provided tool list. "
        "Return exactly one action at a time. If more evidence is "
        "needed, call an appropriate tool; if the answer is sufficiently "
        "supported, return the final answer. Task- and tool-specific "
        "usage patterns (good / bad trajectory examples) are provided "
        "inside each tool's description — those examples adapt to "
        "whether the current task is single-image or multi-frame, so "
        "follow them for the concrete call shape."
    )
    DEFAULT_NO_TOOL_SYSTEM_PROMPT = (
        "You are a helpful AI assistant. Answer the task directly."
    )

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        contract: StructuredOutputContract | None = None,
    ) -> None:
        self.config: dict[str, Any] = config or {}
        self.n_retries: int = self.config.get("n_retries", 3)
        self.reasoning_mode: str = self.config.get("reasoning_mode", "off")
        if self.reasoning_mode not in {"on", "off"}:
            raise ValueError(
                f"Unsupported reasoning_mode {self.reasoning_mode!r}. "
                "Expected one of: 'on', 'off'."
            )
        self.enable_cot_prompt: bool = bool(self.config.get("enable_cot_prompt", False))
        self._contract: StructuredOutputContract = contract or self._default_contract()
        self._contract.set_reasoning_mode(self.reasoning_mode)
        self._contract.set_enable_cot_prompt(self.enable_cot_prompt)
        # Content can be str (text-only) or list[dict] (multimodal)
        self._conversation: list[dict[str, Any]] = []
        self._tool_schemas: list[ToolSchema] = []
        self._total_usage: dict[str, int] = self._empty_usage()
        self._total_cost: dict[str, float] = self._empty_cost()
        # Cross-turn dedupe of image payloads: the env keeps the task-level
        # frame in every obs and appends perceive overlays cumulatively, so a
        # naive per-turn serialization would retransmit the original frame on
        # every step. We dedupe at the agent consumer by remembering which
        # image URLs have already been emitted in this episode.
        self._sent_image_urls: set[str] = set()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def act(self, observation: dict[str, Any]) -> AgentResponse:
        """Choose an action given the current observation.

        1. On the first call, builds the system prompt from
           :class:`~surgagent.core.schema.ToolSchema` objects.
        2. Encodes the observation as a user message.
        3. Calls the LLM with retry logic.
        4. Delegates parsing to the active
           :class:`~surgagent.agents.structured_output.base.StructuredOutputContract`.

        Parameters
        ----------
        observation :
            The observation dict from ``SurgEnv.step()`` / ``SurgEnv.reset()``.

        Returns
        -------
        AgentResponse
        """
        self._contract.set_runtime_context(observation)

        # Refresh ``_tool_schemas`` from obs every step so the contract's
        # xgrammar schema reflects the current ``available_tools``. The env
        # narrows ``available_tools`` to only ``submit`` inside the
        # force-submit window (last K steps); without this refresh the
        # step-0 schema would keep allowing ``perceive`` / ``retrieve`` at the
        # token level, leaving force-submit as a prompt-only hint that
        # Qwen2.5-VL and similar models ignored in sweep_v14.
        raw_tools = observation.get("available_tools", [])
        self._tool_schemas = [
            ToolSchema.from_dict(t) if isinstance(t, dict) else t
            for t in raw_tools
        ]

        # Build the system prompt only once (on the first call). Rebuilding
        # it per step would duplicate the tool catalogue in the conversation
        # history and change the raw request every turn.
        if not self._conversation:
            system = self._build_system_prompt(self._tool_schemas)
            self._conversation.append({"role": "system", "content": system})

        self._conversation.append(self._obs_to_messages(observation))

        # Extra API kwargs from the parser (e.g. response_format, guided_json)
        # — computed from the freshly refreshed ``_tool_schemas`` so the
        # emitted schema always matches the current available_tools.
        extra = self._contract.request_kwargs(self._tool_schemas)

        # LLM call with retry on parse failure
        last_error = "No attempts made."
        usage: dict[str, int] = {}
        cost: dict[str, float] = {}
        for attempt in range(self.n_retries):
            # Snapshot the request exactly as sent for step-level logging.
            request_payload = deepcopy(self._conversation)
            llm_response, usage = self._call_llm(request_payload, **extra)
            cost = self._estimate_cost(usage)
            self._accumulate_usage(usage)
            self._accumulate_cost(cost)

            result = self._contract.parse(llm_response)
            raw_content = llm_response.content or ""

            if isinstance(result, AgentStep):
                self._conversation.append({"role": "assistant", "content": raw_content})
                return AgentResponse(
                    step=result,
                    raw_request=request_payload,
                    raw_response=raw_content,
                    usage=usage,
                    cost=cost,
                )

            if isinstance(result, ParsedText):
                self._conversation.append({"role": "assistant", "content": raw_content})
                return AgentResponse(
                    parsed_text=result.text,
                    reasoning_text=result.reasoning,
                    raw_request=request_payload,
                    raw_response=result.raw or raw_content,
                    usage=usage,
                    cost=cost,
                    parsed_ok=True,
                )

            # result is ActionParseError — feed back for self-correction
            last_error = result.reason
            if attempt < self.n_retries - 1:
                self._conversation.append({"role": "assistant", "content": raw_content})
                self._conversation.append({
                    "role": "user",
                    "content": self._contract.repair_prompt(last_error),
                })

        return AgentResponse(
            raw_request=request_payload if "request_payload" in locals() else [],
            raw_response=raw_content if "raw_content" in locals() else "",
            usage=usage,
            cost=cost,
            error=last_error,
        )

    def reset(self) -> None:
        """Clear conversation history and tool cache for a new episode."""
        self._conversation.clear()
        self._tool_schemas = []
        self._total_usage = self._empty_usage()
        self._total_cost = self._empty_cost()
        self._sent_image_urls.clear()

    @property
    def total_usage(self) -> dict[str, int]:
        """Cumulative token usage across the current episode."""
        return dict(self._total_usage)

    @property
    def total_cost(self) -> dict[str, float]:
        """Cumulative estimated USD cost across the current episode."""
        return dict(self._total_cost)

    def _default_contract(self) -> StructuredOutputContract:
        """Select the default output contract from the agent config."""
        if self.config.get("no_tool"):
            return DirectAnswerContract()
        return TextJSONContract()

    def _default_system_prompt(self) -> str:
        """Select the default base system prompt for the current mode."""
        if self._contract.returns_text_response():
            return self.DEFAULT_NO_TOOL_SYSTEM_PROMPT
        return self.DEFAULT_SYSTEM_PROMPT

    def _prompt_caching_options(self) -> dict[str, Any]:
        """Normalize the shared ``prompt_caching`` config shape.

        Supported forms:
        - ``False`` / ``None``: disabled
        - ``True``: enabled with provider defaults
        - ``dict``: enabled with provider-specific options
        """
        raw = self.config.get("prompt_caching")
        if raw in (None, False):
            return {}
        if raw is True:
            return {"enabled": True}
        if isinstance(raw, dict):
            options = dict(raw)
            enabled = options.pop("enabled", True)
            return options if enabled else {}
        raise ValueError(
            "Unsupported prompt_caching config. Expected bool or dict."
        )

    # ------------------------------------------------------------------
    # Abstract / overridable
    # ------------------------------------------------------------------

    @abstractmethod
    def _call_llm(
        self,
        messages: list[dict[str, Any]],
        **extra_kwargs: Any,
    ) -> tuple[LLMResponse, dict[str, int]]:
        """Make one LLM request.

        Parameters
        ----------
        messages:
            OpenAI-compatible list of message dicts.
        **extra_kwargs:
            Additional keyword arguments forwarded to the API call.
            Populated by ``StructuredOutputContract.request_kwargs()`` — e.g.
            ``response_format``, ``tools``, ``extra_body``.

        Returns
        -------
        LLMResponse
            Normalised response (content, tool_calls, raw object).
        usage : dict
            Token usage: ``{"prompt_tokens": int, "completion_tokens": int, ...}``
        """

    def _build_system_prompt(self, tools: list[ToolSchema]) -> str:
        """Build the system prompt for the current episode.

        Combines the base agent description with the output-format instructions
        and tool descriptions provided by the active ``StructuredOutputContract``.

        Override the ``"system_prompt"`` config key to change the base text.
        Override the ``StructuredOutputContract`` to change format instructions and tool
        presentation simultaneously.
        """
        if "system_prompt" in self.config:
            base = self.config["system_prompt"]
        else:
            base = self._default_system_prompt()
        # Backward compat: replace {ACTION_FORMAT} in custom system prompts
        base = base.replace("{ACTION_FORMAT}", self.ACTION_FORMAT)
        suffix = self._contract.system_prompt_suffix(tools)
        if suffix:
            return f"{base}\n\n{suffix}"
        return base

    def _build_system_prompt_openai_functions(self, tools: list[ToolSchema]) -> tuple[str, list[dict]]:
        """Alternative: return (system_prompt, openai_tools_list).

        Use this when calling the OpenAI API with native function-calling
        (``tools=[...]`` parameter) instead of text-based tool descriptions.
        """
        base = self.config.get("system_prompt", "You are a helpful AI agent.")
        openai_tools = [s.to_openai_function() for s in tools]
        return base, openai_tools

    # ------------------------------------------------------------------
    # Observation encoding
    # ------------------------------------------------------------------

    def _obs_to_messages(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Convert an observation to a user message dict for the conversation.

        Returns a message with ``role="user"`` and text-only content by default.
        Override in vision-capable subclasses to return multimodal content
        (``content`` as a list of text + image blocks).

        Parameters
        ----------
        obs:
            The observation dict from ``SurgEnv.step()`` / ``SurgEnv.reset()``.

        Returns
        -------
        dict
            OpenAI-compatible message dict, e.g.
            ``{"role": "user", "content": "Goal: ..."}`` for text-only or
            ``{"role": "user", "content": [{"type": "text", "text": "..."}, ...]}``
            for multimodal.
        """
        return {"role": "user", "content": self._obs_to_text(obs)}

    @staticmethod
    def _obs_to_text(obs: dict[str, Any]) -> str:
        """Convert an observation dict to a human-readable text string.

        When only a goal is present (no context, output, or error) the goal
        string is returned verbatim — no labels or step counter — so single-turn
        direct-answer tasks receive a clean instruction prompt.  The labelled
        multi-section format is used only in multi-turn agentic episodes where
        the model needs to track state across steps.
        """
        has_context = bool(obs.get("context"))
        has_output = obs.get("output") is not None
        has_error = bool(obs.get("error"))

        if "goal" in obs and not has_context and not has_output and not has_error:
            return obs["goal"]

        lines = []
        # Emit the goal only on the first turn (``step == 0``). Later turns
        # already have the goal anchored in ``user_0`` of the conversation
        # history, so repeating it here would just duplicate prompt tokens.
        if "goal" in obs and obs.get("step", 0) == 0:
            lines.append(f"Goal: {obs['goal']}")
        if has_context:
            import json as _json  # noqa: PLC0415
            lines.append(f"Context: {_json.dumps(obs['context'])}")
        if has_output:
            lines.append(f"Last tool output:\n{obs['output']}")
        if has_error:
            lines.append(f"Last tool error: {obs['error']}")
        action_hint = obs.get("action_hint")
        if action_hint:
            lines.append(f"Action hint: {action_hint}")
        force_submit = obs.get("force_submit")
        force_submit_active = (
            force_submit is True
            or (
                isinstance(force_submit, dict)
                and force_submit.get("active") is True
            )
        )
        if force_submit_active:
            lines.append(
                "Force submit: you MUST call `submit` now — no other tool is "
                "allowed for the remaining steps of this episode."
            )
        available = obs.get("available_tools")
        if isinstance(available, list) and available:
            names = [
                t.get("name") if isinstance(t, dict) else getattr(t, "name", str(t))
                for t in available
            ]
            lines.append(f"Available tools: {', '.join(str(n) for n in names if n)}")
        lines.append(f"Step: {obs.get('step', '?')}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Usage accounting
    # ------------------------------------------------------------------

    @staticmethod
    def _empty_usage() -> dict[str, int]:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    @staticmethod
    def _empty_cost() -> dict[str, float]:
        return {
            "prompt_cost_usd": 0.0,
            "completion_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "total_cost_without_cache_usd": 0.0,
            "cache_savings_usd": 0.0,
        }

    def _estimate_cost(self, usage: dict[str, int]) -> dict[str, float]:
        pricing_override = self.config.get("pricing")
        return estimate_usage_cost(
            self.config.get("model"),
            usage,
            pricing_override=pricing_override if isinstance(pricing_override, dict) else None,
            prompt_caching=self._prompt_caching_options(),
        )

    def _accumulate_usage(self, usage: dict[str, int]) -> None:
        for key, value in (usage or {}).items():
            self._total_usage[key] = self._total_usage.get(key, 0) + int(value or 0)

    def _accumulate_cost(self, cost: dict[str, float]) -> None:
        for key, value in (cost or {}).items():
            self._total_cost[key] = self._total_cost.get(key, 0.0) + float(value or 0.0)
