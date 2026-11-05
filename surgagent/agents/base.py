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
    # Per-token logprobs for this step's generation (tau2-uq shape), when the
    # backend was asked to return them. ``None`` otherwise.
    logprobs: list[dict[str, Any]] | None = None
    # ``choices[0].finish_reason`` from the accepted generation: "stop" (the
    # model ended its turn), "length" (it hit the token budget mid-generation),
    # etc. Recorded so a truncated-but-honored turn is visible directly instead
    # of reverse-engineered from repair strings in the next step's raw_request.
    finish_reason: str | None = None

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
        "knowledge — you have general reasoning ability plus tools that can "
        "re-examine what is already in front of you and supply the domain "
        "knowledge you lack.\n\n"
        "Reason the problem through before you act. Keep that reasoning in "
        "your thinking, not in your reply. Settle three things first: the form "
        "the answer must take and the values allowed; the look-alikes you must "
        "rule out, and how; and what evidence is still missing. A hunch about "
        "a name or a criterion is not evidence — you have no surgical training, "
        "so \"I think this instrument is called X\" or \"I think this counts as "
        "meeting the criterion\" is a gap to close, not an answer to give. A "
        "judgement you can read off the image, in words you already understand, "
        "is different: that judgement is the answer the task asks for, and "
        "looking at the same frame again will not make it truer.\n\n"
        "ON EVERY LATER STEP, do not re-frame the task. The task reminder at "
        "the top of each turn carries your original goal; stay consistent with "
        "the answer shape, candidates, and discriminators you fixed on your "
        "first turn. "
        "Read the newest tool result, update which gaps remain, and take the "
        "single next action that closes the most important remaining gap.\n\n"
        # The word action is reserved elsewhere in this prompt for the tool call
        # the agent emits (Return exactly one action at a time), so it cannot
        # also mean what is happening in the frame — the model can read the rule
        # as being about tool choice. Interpretation keeps it about the image.
        "Never assert a feature you did not observe, and never default to the "
        "most visually salient interpretation without ruling out its "
        "look-alikes.\n\n"
        # Paragraph split (tool routing / when to submit / hard constraints) is
        # load-bearing: this used to be one 12-sentence block mixing all three,
        # with the routing rule — the most important one — buried in its middle
        # as a 64-word sentence.
        "Decide whether to use a tool only after you have reasoned. If a "
        "specific gap remains that you can name, call the tool that closes "
        "that kind of gap. perceive closes a visibility gap: it re-proposes "
        "regions over a frame and returns unlabelled geometry, so it can never "
        "tell you what something is called. web_search closes a knowledge gap: "
        "a name, a phase, or what a criterion requires — none of which "
        "re-examining pixels will answer. Every tool listed for this turn is "
        "live and callable: if you catch yourself writing that you cannot look "
        "something up, call the tool instead of reasoning around the gap. "
        "If the task tells you to judge from what is visible, that constrains "
        "where your visual evidence comes from; it never forbids you from "
        "looking up what a term or criterion means.\n\n"
        "Before any tool call other "
        "than submit, say in one sentence what you do not know, why that tool "
        "can supply it, and what a different result would make you answer "
        "instead. If no result would change your answer, you have no gap — "
        "submit. If your reasoning has already reached "
        "the answer, submit it — do not spend a step on a tool whose result you "
        "have already decided to ignore. If no gap remains and you "
        "are confident, submit; a tool "
        "call you cannot tie to a named gap adds nothing and costs a step. Avoid "
        "redundant tool calls when earlier tool results already provide "
        "sufficient evidence.\n\n"
        "Do not invent tool names, parameters, "
        "observations, or evidence. Only choose actions from the provided tool "
        "list. Return exactly one action at a time. Task- and tool-specific "
        "usage patterns (good / bad trajectory examples) are provided "
        "inside each tool's description — those examples adapt to "
        "whether the current task is single-image or multi-frame, so "
        "follow them for the concrete call shape."
    )
    # No-tool is a single-shot VQA: the model answers in one turn and cannot
    # act, so the agent-style task decomposition/anchoring (identify a gap ->
    # gather it with a tool) is pointless here — a gap it "identifies" can never
    # be filled. The base prompt therefore stays role-only; the
    # DirectAnswerContract adds a plain step-by-step CoT instruction (mode-aware)
    # plus the JSON answer shape. Task decomposition lives only in the
    # tool-calling DEFAULT_SYSTEM_PROMPT.
    DEFAULT_NO_TOOL_SYSTEM_PROMPT = (
        "You are answering a surgical visual question. You do NOT have "
        "specialized surgical expertise — reason carefully from what you can "
        "see."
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
        # Goal anchoring: the env only ships ``goal`` in the initial
        # observation (``_augment_obs`` drops it from later steps), so we
        # stash it at step 0 and re-inject a compact reminder on every later
        # turn. This keeps long multi-step trajectories anchored to the
        # original task and to the step-0 framing instead of drifting once the
        # goal has scrolled far up the KV-cached history.
        self._anchor_goal: str = ""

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

        obs_messages = self._obs_to_messages(observation)
        if isinstance(obs_messages, dict):
            obs_messages = [obs_messages]
        self._conversation.extend(obs_messages)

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
                self._conversation.append(self._contract.assistant_message(llm_response))
                return AgentResponse(
                    step=result,
                    raw_request=request_payload,
                    raw_response=raw_content,
                    usage=usage,
                    cost=cost,
                    logprobs=llm_response.logprobs,
                    finish_reason=llm_response.finish_reason,
                )

            if isinstance(result, ParsedText):
                self._conversation.append(self._contract.assistant_message(llm_response))
                return AgentResponse(
                    parsed_text=result.text,
                    reasoning_text=result.reasoning,
                    raw_request=request_payload,
                    raw_response=result.raw or raw_content,
                    usage=usage,
                    cost=cost,
                    parsed_ok=True,
                    logprobs=llm_response.logprobs,
                    finish_reason=llm_response.finish_reason,
                )

            # result is ActionParseError — feed back for self-correction
            last_error = result.reason
            if attempt < self.n_retries - 1:
                self._conversation.extend(
                    self._contract.repair_messages(llm_response, last_error)
                )

        return AgentResponse(
            raw_request=request_payload if "request_payload" in locals() else [],
            # Prefer content, but fall back to the thinking trace: a truncated
            # <think> block leaves content empty, and without this the minutes
            # of generation that caused the failure are recorded as "".
            raw_response=(
                self._salvage_raw(llm_response) if "llm_response" in locals() else ""
            ),
            usage=usage,
            cost=cost,
            error=last_error,
            finish_reason=(
                llm_response.finish_reason if "llm_response" in locals() else None
            ),
        )

    @staticmethod
    def _salvage_raw(response: LLMResponse) -> str:
        """Best available raw text for a failed turn (content, else thinking)."""
        if response.content:
            return response.content
        return response.reasoning_content or ""

    def reset(self) -> None:
        """Clear conversation history and tool cache for a new episode."""
        self._conversation.clear()
        self._tool_schemas = []
        self._total_usage = self._empty_usage()
        self._total_cost = self._empty_cost()
        self._sent_image_urls.clear()
        self._anchor_goal = ""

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
        # Backward compat: replace placeholders in custom system prompts.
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

    def _obs_to_messages(self, obs: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
        """Convert an observation to conversation message dict(s).

        Returns a single message with ``role="user"`` and text-only content by
        default. Override in vision-capable subclasses to return multimodal
        content (``content`` as a list of text + image blocks). Overrides may
        also return a list when one observation maps to several conversation
        entries (e.g. a native tool-result message followed by a user message).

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
        prefix, include_result = self._native_result_prefix(obs)
        user = {
            "role": "user",
            "content": self._obs_to_text(obs, include_tool_result=include_result),
        }
        if prefix:
            return [*prefix, user]
        return user

    def _native_result_prefix(
        self, obs: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], bool]:
        """Tool-result messages preceding this turn's user message.

        Returns ``(prefix_messages, include_tool_result_in_user_text)``. With a
        text-protocol contract, or when no tool call is awaiting an answer, the
        prefix is empty and the tool output stays in the user text. With a
        native contract and a pending call, the result is emitted as a protocol
        message paired to the call id — the pending call MUST be answered
        before any other message, so one is always emitted (with a placeholder
        body if the observation carries no output).
        """
        if not self._contract.carries_tool_results_natively():
            return [], True
        call_id = self._pending_native_tool_call_id()
        if call_id is None:
            return [], True
        message = self._contract.tool_result_message(
            self._obs_result_text(obs), call_id
        )
        return [message], False

    def _pending_native_tool_call_id(self) -> str | None:
        """Call id of the tool call awaiting a result, if any.

        Derived from the conversation tail rather than in-memory state so it
        survives callers that reset the agent and restore a serialized
        conversation each step (the batch-loop scripts).
        """
        if not self._conversation:
            return None
        last = self._conversation[-1]
        if last.get("role") != "assistant":
            return None
        calls = last.get("tool_calls") or []
        if not calls:
            return None
        first = calls[0]
        if isinstance(first, dict):
            return first.get("id")
        return getattr(first, "id", None)

    @staticmethod
    def _obs_result_text(obs: dict[str, Any]) -> str:
        """Tool output/error rendered as the body of a tool-result message."""
        parts: list[str] = []
        if obs.get("output") is not None:
            parts.append(str(obs["output"]))
        if obs.get("error"):
            parts.append(f"Tool error: {obs['error']}")
        return "\n".join(parts) or "(no output)"

    def _obs_to_text(
        self, obs: dict[str, Any], *, include_tool_result: bool = True
    ) -> str:
        """Convert an observation dict to a human-readable text string.

        When only a goal is present (no context, output, or error) the goal
        string is returned verbatim — no labels or step counter — so single-turn
        direct-answer tasks receive a clean instruction prompt.  The labelled
        multi-section format is used only in multi-turn agentic episodes where
        the model needs to track state across steps.

        ``include_tool_result=False`` omits the tool output/error sections:
        native tool-calling contracts deliver those through a dedicated
        protocol message, leaving only the task-tracking scaffold (goal anchor,
        hints, step counter) in the user text.
        """
        step = obs.get("step", 0)
        # Stash the goal the first time we see it so later turns can re-anchor
        # it (the env strips ``goal`` from step observations).
        if "goal" in obs and step == 0:
            self._anchor_goal = obs["goal"]

        has_context = bool(obs.get("context"))
        has_output = obs.get("output") is not None
        has_error = bool(obs.get("error"))

        if "goal" in obs and not has_context and not has_output and not has_error:
            return obs["goal"]

        lines = []
        # Goal anchor: on later turns the goal has scrolled up the conversation
        # history (and the env no longer ships it), so re-inject a compact
        # reminder before the fresh evidence to keep long trajectories on task.
        anchor = self._anchor_block(step)
        if anchor:
            lines.append(anchor)
        # Emit the full goal only on the first turn (``step == 0``); later turns
        # carry the compact anchor above instead of the full instruction block.
        if "goal" in obs and step == 0:
            lines.append(f"Goal: {obs['goal']}")
        if has_context:
            import json as _json  # noqa: PLC0415
            lines.append(f"Context: {_json.dumps(obs['context'])}")
        if include_tool_result:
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

    def _anchor_block(self, step: Any) -> str:
        """Compact goal reminder injected on every turn after step 0.

        Returns an empty string when anchoring is disabled, on the first turn,
        or before any goal has been seen. Configurable via:

        * ``anchor_goal`` (bool, default ``True``) — master switch, so a clean
          ablation can disable re-injection entirely.
        * ``anchor_goal_max_chars`` (int, optional) — truncate the re-injected
          goal to bound per-turn prompt growth on tasks with long instructions
          (e.g. large candidate-label lists). Falsy / unset means no limit.
        """
        if step == 0:
            return ""
        if not self.config.get("anchor_goal", True):
            return ""
        goal = self._anchor_goal or self._recover_goal_from_history()
        if not goal:
            return ""
        max_chars = self.config.get("anchor_goal_max_chars")
        if isinstance(max_chars, int) and max_chars > 0 and len(goal) > max_chars:
            goal = goal[:max_chars].rstrip() + " …"
        return (
            # Same wording as the system prompt: the model never sees our step
            # numbering, so both must say "first turn" or the reminder and the
            # rule it enforces read as two different instructions.
            "Task reminder (stay consistent with the answer shape and "
            f"candidates you framed on your first turn):\n{goal}"
        )

    def _recover_goal_from_history(self) -> str:
        """Recover the goal from the first user turn when the stash is empty.

        The online runner keeps one agent instance across the episode, so
        ``_anchor_goal`` (set at step 0) survives. The async batch-loop scripts
        instead reset the agent and restore a serialized conversation every
        step, wiping the stash — but ``user_0`` still holds the verbatim goal
        (step-0 ``_obs_to_text`` returns it unlabelled). Pull it back from there
        so anchoring works on both paths.
        """
        for message in self._conversation:
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        return block.get("text", "")
            return ""
        return ""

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
