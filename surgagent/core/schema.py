"""
Orchestration schema: the single source of truth for tool declarations,
action calls, parameter validation, and environment-level contracts.

This module defines the full contract between every layer of the stack:

    ParameterSchema  →  one parameter on a tool
    ToolSchema       →  one tool's complete declaration
    AgentStep        →  one agent decision step (reasoning + action)
    ActionCall       →  the validated, structured action the agent emits
    ValidationResult →  outcome of validating an ActionCall against a ToolSchema
    ObservationSchema→  declares fields always present in every SurgEnv observation
    StepRecord       →  typed payload for a single environment timestep
    EpisodeRecord    →  typed payload for a complete episode
    RewardSpec       →  template descriptor for the reward signal (design TBD)

Why a central schema?
---------------------
Without it the format lives in three places at once:

* ``BaseTool.parameters`` (declaration)
* ``BaseAgent.DEFAULT_SYSTEM_PROMPT`` (LLM instruction)
* ``StepEngine.execute`` (dispatch — with no validation at all)

A single schema object fixes that: tools declare once, agents serialise it
into whatever prompt format they need, and the engine validates against it
before any tool is called.

Supported serialisation targets
--------------------------------
* **Plain text** – ``ToolSchema.to_text()``  (default LLM system-prompt)
* **JSON Schema** – ``ToolSchema.to_json_schema()``
* **OpenAI function-calling** – ``ToolSchema.to_openai_function()``

Example
-------
Declare a tool parameter::

    from surgagent.core.schema import ParameterSchema, ToolSchema

    schema = ToolSchema(
        name="lookup",
        description="Look up a concept in the knowledge base.",
        parameters=[
            ParameterSchema(
                name="keyword",
                type="string",
                description="Term to look up.",
                required=True,
            )
        ],
    )

    # Serialize for an LLM prompt
    print(schema.to_text())

    # Validate an incoming action call
    result = schema.validate_params({"keyword": "trocar"})
    assert result.ok
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, ClassVar, Iterator, Literal

# ──────────────────────────────────────────────────────────────────────────────
# Type system
# ──────────────────────────────────────────────────────────────────────────────

ParamType = Literal["string", "integer", "float", "boolean", "array", "object", "any"]

_PYTHON_TYPE: dict[str, type] = {
    "string": str,
    "integer": int,
    "float": float,
    "boolean": bool,
    "array": list,
    "object": dict,
    "any": object,
}


_DATA_URL_RE = re.compile(r"^(data:(?P<mime>[^;,]+);base64,)(?P<data>.*)$", re.DOTALL)


def _redact_inline_images(value: Any) -> Any:
    """Recursively replace bulky inline image data URLs with compact markers.

    This keeps the request structure useful for debugging while preventing
    JSONL result files from ballooning when prompts include base64-encoded
    images.
    """
    if isinstance(value, dict):
        return {key: _redact_inline_images(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_inline_images(item) for item in value]
    if isinstance(value, str):
        match = _DATA_URL_RE.match(value)
        if match and match.group("mime").startswith("image/"):
            data = match.group("data")
            return (
                f"{match.group(1)}<redacted:{len(data)} base64 chars>"
            )
    return value


# ──────────────────────────────────────────────────────────────────────────────
# ParameterSchema
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ParameterSchema:
    """Typed descriptor for a single tool parameter.

    Attributes
    ----------
    name : str
        Parameter name (must be a valid Python identifier).
    type : ParamType
        Expected value type.
    description : str
        Human / LLM-readable description.
    required : bool
        Whether the parameter must be supplied on every call.
    default : Any
        Default value used when the parameter is absent and not required.
    enum : list | None
        If set, the value must be one of these literals.
    """

    name: str
    type: ParamType = "string"
    description: str = ""
    required: bool = False
    default: Any = None
    enum: list[Any] | None = None

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self, value: Any) -> list[str]:
        """Return a list of error strings (empty = valid).

        Parameters
        ----------
        value:
            The candidate value to validate.
        """
        errors: list[str] = []

        if self.type != "any":
            expected = _PYTHON_TYPE[self.type]
            # Coerce int → float for "float" params
            if self.type == "float" and isinstance(value, int):
                value = float(value)
            if not isinstance(value, expected):
                errors.append(
                    f"Parameter '{self.name}' expects type '{self.type}', "
                    f"got {type(value).__name__!r}."
                )

        if self.enum is not None and value not in self.enum:
            errors.append(
                f"Parameter '{self.name}' must be one of {self.enum}, got {value!r}."
            )

        return errors

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_json_schema(self) -> dict[str, Any]:
        """Return a JSON Schema fragment for this parameter.

        ``type="any"`` is represented as an empty object (the JSON Schema
        idiom for "match anything"). Emitting ``{"type": {}}`` would be
        invalid JSON Schema — xgrammar rejects it outright.
        """
        schema: dict[str, Any] = {"description": self.description}
        if self.type != "any":
            schema["type"] = self.type
        if self.enum:
            schema["enum"] = self.enum
        if self.default is not None:
            schema["default"] = self.default
        return schema

    def to_text(self, indent: str = "    ") -> str:
        """One-line human-readable description."""
        req = "required" if self.required else "optional"
        base = f"{indent}{self.name} ({self.type}, {req}): {self.description}"
        if self.enum:
            base += f"  [choices: {self.enum}]"
        if self.default is not None:
            base += f"  [default: {self.default!r}]"
        return base

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "description": self.description,
            "required": self.required,
            "default": self.default,
            "enum": self.enum,
        }


# ──────────────────────────────────────────────────────────────────────────────
# ToolSchema
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ToolSchema:
    """Complete declaration of a single tool.

    Attributes
    ----------
    name : str
        Unique tool name (the action string the agent emits).
    description : str
        What the tool does.
    parameters : list[ParameterSchema]
        Ordered list of parameter descriptors.
    params_schema_override : dict | None
        Optional full JSON Schema for the params object. When non-None,
        :meth:`to_json_schema` returns it verbatim instead of composing one
        from ``parameters``. Tools whose params shape varies at runtime
        (e.g. SubmitTool's ``answer`` field depends on the active task)
        use this to inject a task-aware schema. See issue #100.
    """

    name: str
    description: str = ""
    parameters: list[ParameterSchema] = field(default_factory=list)
    params_schema_override: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate_params(self, params: dict[str, Any]) -> "ValidationResult":
        """Validate a params dict against this tool's parameter declarations.

        Checks:
        * All required parameters are present.
        * Present parameters pass their individual type / enum constraints.
        * No undeclared parameters are passed (warning, not error).

        Returns
        -------
        ValidationResult
        """
        errors: list[str] = []
        warnings: list[str] = []

        declared_names = {p.name for p in self.parameters}

        # Check required params and type-validate present params
        for param in self.parameters:
            if param.name in params:
                errors.extend(param.validate(params[param.name]))
            elif param.required:
                errors.append(
                    f"Required parameter '{param.name}' is missing."
                )

        # Warn about undeclared params
        for key in params:
            if key not in declared_names:
                warnings.append(
                    f"Unexpected parameter '{key}' (not declared in schema)."
                )

        return ValidationResult(errors=errors, warnings=warnings)

    # ------------------------------------------------------------------
    # Serialisation: plain text (LLM prompt)
    # ------------------------------------------------------------------

    def to_text(self) -> str:
        """Human-readable description for inclusion in LLM system prompts.

        Example output::

            [lookup] Look up a concept in the knowledge base.
              keyword (string, required): Term to look up.
        """
        lines = [f"[{self.name}] {self.description}"]
        for p in self.parameters:
            lines.append(p.to_text())
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Serialisation: JSON Schema
    # ------------------------------------------------------------------

    def to_json_schema(self) -> dict[str, Any]:
        """Return a JSON Schema ``object`` describing the params dict.

        If :attr:`params_schema_override` is set, returns a shallow copy of
        it verbatim (used by SubmitTool to inject a task-aware schema).
        """
        if self.params_schema_override is not None:
            return dict(self.params_schema_override)
        properties = {p.name: p.to_json_schema() for p in self.parameters}
        required = [p.name for p in self.parameters if p.required]
        schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
        }
        if required:
            schema["required"] = required
        return schema

    # ------------------------------------------------------------------
    # Serialisation: OpenAI function-calling
    # ------------------------------------------------------------------

    def to_openai_function(self) -> dict[str, Any]:
        """Return an OpenAI function-calling tool definition dict.

        Compatible with ``openai.chat.completions.create(tools=[...])``.

        Example output::

            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up a concept...",
                    "parameters": { "type": "object", "properties": {...}, ... }
                }
            }
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.to_json_schema(),
            },
        }

    # ------------------------------------------------------------------
    # Dict (for observations / serialisation)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "parameters": [p.to_dict() for p in self.parameters],
        }
        if self.params_schema_override is not None:
            out["params_schema_override"] = dict(self.params_schema_override)
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ToolSchema":
        return cls(
            name=d["name"],
            description=d.get("description", ""),
            parameters=[
                ParameterSchema(**{k: v for k, v in p.items() if k in ParameterSchema.__dataclass_fields__})
                for p in d.get("parameters", [])
            ],
            params_schema_override=(
                dict(d["params_schema_override"])
                if d.get("params_schema_override") is not None
                else None
            ),
        )


# ──────────────────────────────────────────────────────────────────────────────
# ValidationResult
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    """Outcome of validating an :class:`ActionCall` against a :class:`ToolSchema`.

    Attributes
    ----------
    errors : list[str]
        Hard errors that should prevent the tool from executing.
    warnings : list[str]
        Non-fatal notices (e.g. unexpected extra params).
    """

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """``True`` when there are no hard errors."""
        return len(self.errors) == 0

    def __str__(self) -> str:
        parts = []
        if self.errors:
            parts.append("Errors:\n" + "\n".join(f"  - {e}" for e in self.errors))
        if self.warnings:
            parts.append("Warnings:\n" + "\n".join(f"  - {w}" for w in self.warnings))
        return "\n".join(parts) if parts else "OK"


# ──────────────────────────────────────────────────────────────────────────────
# AgentStep
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class AgentStep:
    """One agent decision step: optional rationale plus a concrete action.

    ``reasoning`` lives at the step level rather than inside the constrained
    action schema. This keeps free-form rationale separate from the tool/action
    object that downstream validation and dispatch depend on.

    Attributes
    ----------
    reasoning : str | None
        Optional brief rationale for the next concrete tool call or final
        submission.
    action_call : ActionCall | None
        Parsed concrete action for this step. ``None`` for no-tool direct-answer
        mode or on parse failure.
    raw : str
        Raw model text before parsing.
    """

    reasoning: str | None = None
    action_call: "ActionCall | None" = None
    # Preserve the backend-native text so later analysis can compare the
    # normalized step view against the original model output.
    raw: str = ""


# ──────────────────────────────────────────────────────────────────────────────
# ActionCall
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ActionCall:
    """A structured, parsed action emitted by an agent.

    This is the canonical constrained action that flows from agent → engine.
    Free-form rationale is intentionally excluded so downstream validation and
    dispatch can keep a narrow, tool-oriented schema.

    Attributes
    ----------
    action : str
        Tool name to invoke.
    params : dict
        Parameters to pass to the tool.
    raw : str
        Raw LLM text before parsing (kept for debugging).
    call_id : str | None
        Provider-assigned tool-call id when the action came from a native
        tool-calling response. Used to pair the tool result message with the
        call that requested it; ``None`` for text-protocol parses. Like
        ``raw``, this is transport metadata and stays out of :meth:`to_dict`.
    """

    action: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    call_id: str | None = None

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    @classmethod
    def parse(cls, raw: str) -> "ActionCall | ActionParseError":
        """Parse an :class:`ActionCall` from raw LLM output.

        Accepts JSON either bare or inside a markdown code fence.
        The first ``{...}`` block in the text is extracted.

        Returns either an :class:`ActionCall` or an :class:`ActionParseError`.
        """
        text = raw.strip()

        # Strip markdown code fence
        fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if fence:
            text = fence.group(1).strip()

        # Find first JSON object
        obj = re.search(r"\{[\s\S]*\}", text)
        if not obj:
            return ActionParseError(
                raw=raw, reason=f"No JSON object found in: {raw[:200]!r}"
            )

        try:
            data = json.loads(obj.group())
        except json.JSONDecodeError as exc:
            # Some models (e.g. InternVL2.5-8B) truncate the output and omit
            # the final closing brace(s). Try repairing by appending `}` up to
            # 5 times before giving up.
            repaired = obj.group()
            for _ in range(5):
                repaired += "}"
                try:
                    data = json.loads(repaired)
                    break
                except json.JSONDecodeError:
                    continue
            else:
                return ActionParseError(raw=raw, reason=f"JSON decode error: {exc}")

        # Ignore extra top-level keys and only extract the concrete tool/action
        # payload that environment dispatch actually depends on. Some models
        # wrap the payload in an ``action_call`` key; unwrap it as a fallback.
        action = data.get("action")
        params = data.get("params", {})
        if not action and isinstance(data.get("action_call"), dict):
            inner = data["action_call"]
            action = inner.get("action")
            params = inner.get("params", {})

        if not action:
            return ActionParseError(raw=raw, reason="'action' key missing from JSON.")
        if not isinstance(action, str):
            return ActionParseError(raw=raw, reason=f"'action' must be a string, got {type(action).__name__}.")
        if not isinstance(params, dict):
            return ActionParseError(raw=raw, reason=f"'params' must be a JSON object, got {type(params).__name__}.")

        return cls(action=action, params=params, raw=raw)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "params": self.params}

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    def __str__(self) -> str:
        params_str = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"{self.action}({params_str})"


# ──────────────────────────────────────────────────────────────────────────────
# ActionParseError
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ActionParseError:
    """Returned by :meth:`ActionCall.parse` when parsing fails.

    Not an exception — callers check ``isinstance(result, ActionParseError)``.
    """

    raw: str
    reason: str

    def __str__(self) -> str:
        return f"ActionParseError: {self.reason}"


# ──────────────────────────────────────────────────────────────────────────────
# ObservationSchema
# ──────────────────────────────────────────────────────────────────────────────

# Fields always present in every SurgEnv observation (injected by _augment_obs)
_BASE_OBS_FIELDS: list[ParameterSchema] = [
    ParameterSchema(
        name="goal",
        type="string",
        description="Natural-language task description shown to the agent.",
        required=True,
    ),
    ParameterSchema(
        name="available_tools",
        type="array",
        description="Serialised list of ToolSchema dicts for all tools the agent may call.",
        required=True,
    ),
    ParameterSchema(
        name="chat_messages",
        type="array",
        description="Full conversation history for the current episode.",
        required=True,
    ),
    ParameterSchema(
        name="step",
        type="integer",
        description="Current step index (0 at reset).",
        required=True,
    ),
    ParameterSchema(
        name="elapsed_time",
        type="float",
        description="Wall-clock seconds elapsed since the episode started.",
        required=True,
    ),
]


@dataclass
class ObservationSchema:
    """Declares the fields present in every SurgEnv observation dict.

    The base schema covers the five fields injected by
    :meth:`~surgagent.core.env.SurgEnv._augment_obs`. Environment-specific
    fields (e.g. ``media``, ``report``) are added via :meth:`with_extra`.

    Attributes
    ----------
    fields : list[ParameterSchema]
        Ordered list of field descriptors.

    Examples
    --------
    ::

        # Use the standard base fields only
        schema = ObservationSchema.base()

        # Extend with domain-specific fields
        schema = ObservationSchema.with_extra(
            ParameterSchema(name="media", type="array", description="Ordered media descriptors."),
        )

        # Validate an observation dict
        result = schema.validate(obs)
        assert result.ok, result
    """

    fields: list[ParameterSchema] = field(default_factory=list)

    @classmethod
    def base(cls) -> "ObservationSchema":
        """Return a schema with only the five standard SurgEnv base fields."""
        return cls(fields=list(_BASE_OBS_FIELDS))

    @classmethod
    def with_extra(cls, *extra: ParameterSchema) -> "ObservationSchema":
        """Return a schema with the base fields plus additional env-specific ones."""
        return cls(fields=list(_BASE_OBS_FIELDS) + list(extra))

    def validate(self, obs: dict[str, Any]) -> ValidationResult:
        """Check that *obs* contains all required fields with correct types.

        Returns
        -------
        ValidationResult
            ``.ok`` is ``True`` when all required fields are present and valid.
        """
        errors: list[str] = []
        warnings: list[str] = []

        declared_names = {f.name for f in self.fields}

        for f in self.fields:
            if f.name in obs:
                errors.extend(f.validate(obs[f.name]))
            elif f.required:
                errors.append(f"Required observation field '{f.name}' is missing.")

        for key in obs:
            if key not in declared_names:
                warnings.append(f"Undeclared observation field '{key}'.")

        return ValidationResult(errors=errors, warnings=warnings)

    def field_names(self) -> list[str]:
        """Return the list of declared field names."""
        return [f.name for f in self.fields]

    def to_dict(self) -> dict[str, Any]:
        return {"fields": [f.to_dict() for f in self.fields]}


# ──────────────────────────────────────────────────────────────────────────────
# RewardSpec  (template — reward design TBD)
# ──────────────────────────────────────────────────────────────────────────────

RewardType = Literal["binary", "continuous", "sparse", "dense", "shaped", "unknown"]


@dataclass
class RewardSpec:
    """Template descriptor for the reward signal of an environment.

    This is a *design placeholder*.  The fields document intent but are not
    enforced at runtime — actual reward computation lives in the environment's
    ``compute_outcome_reward`` / ``compute_step_reward`` methods.

    Attributes
    ----------
    type : RewardType
        High-level characterisation of the reward signal.
    range : tuple[float, float]
        Expected ``(min, max)`` range of individual reward values.
    terminal : bool
        Whether a terminal (outcome) reward is given at episode end.
    stepwise : bool
        Whether a per-step reward is given on every non-terminal step.
    description : str
        Free-text note on the reward design rationale.

    Examples
    --------
    ::

        # Placeholder for an environment under active design
        spec = RewardSpec()   # type="unknown"

        # Concrete binary outcome reward
        spec = RewardSpec(
            type="binary",
            range=(0.0, 1.0),
            terminal=True,
            stepwise=False,
            description="1.0 if the submitted answer matches ground truth, else 0.0.",
        )
    """

    type: RewardType = "unknown"
    range: tuple[float, float] = (0.0, 1.0)
    terminal: bool = True
    stepwise: bool = False
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "range": list(self.range),
            "terminal": self.terminal,
            "stepwise": self.stepwise,
            "description": self.description,
        }


# ──────────────────────────────────────────────────────────────────────────────
# StepRecord
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class StepRecord:
    """Typed payload for a single environment timestep.

    Attributes
    ----------
    step : int
        Zero-based step index within the episode.
    action : ActionCall | None
        The parsed tool action in tool-calling mode, or ``None`` in no-tool
        mode and on parse error.
    reasoning : str | None
        Optional per-step rationale logged alongside the parsed action.
    observation : dict
        The observation returned by ``env.step()`` (post-augmentation).
    reward : float
        Scalar reward for this step.
    terminated : bool
        ``True`` if the tool flagged episode termination.
    truncated : bool
        ``True`` if the step limit was reached.
    direct_answer : str | None
        Parsed plain-text answer recorded in no-tool mode. ``None`` in
        tool-calling mode.
    tool_success : bool
        Whether the tool executed successfully (``False`` on validation/dispatch error).
    validation : ValidationResult
        Schema validation result for the action's params.
    elapsed : float
        Wall-clock seconds since the episode started at the time of this step.
    raw_response : str
        Raw LLM output before parsing (empty string on non-error steps).
    raw_request : list[dict[str, Any]]
        Raw model input payload that produced this step's output.
    error : str
        Agent-level error message when the response could not be parsed.
    tool_error : str
        Tool execution error when a parsed action reached the environment but
        the tool failed or was rejected. Kept separate from ``error`` so
        parser failures and tool failures can be analyzed independently.
    tool_metadata : dict
        Tool-provided metadata for this step, such as guardrail details,
        retrieval observables, or artifact provenance.
    """

    step: int
    action: ActionCall | None
    observation: dict[str, Any]
    reward: float
    terminated: bool
    truncated: bool
    # Reasoning is logged at the step level rather than inside ActionCall so
    # we can analyze model rationale without widening the constrained action schema.
    reasoning: str | None = None
    direct_answer: str | None = None
    tool_success: bool = True
    validation: ValidationResult = field(default_factory=ValidationResult)
    elapsed: float = 0.0
    raw_response: str = ""
    # Keep the exact request payload used for this step. This is useful for
    # backend audits, prompt debugging, and future trajectory analysis.
    raw_request: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    tool_error: str = ""
    tool_metadata: dict[str, Any] = field(default_factory=dict)
    # Per-generated-token logprobs for this step in tau2-uq-artifacts shape,
    # when captured. Serialized as ``token_logprobs`` in the episodic JSONL.
    logprobs: list[dict[str, Any]] | None = None
    # ``finish_reason`` of the accepted generation for this step: "stop",
    # "length" (truncated), etc. Lets a truncated turn be counted directly
    # rather than inferred from repair strings. ``None`` when the backend did
    # not report it.
    finish_reason: str | None = None

    @property
    def done(self) -> bool:
        """``True`` when the episode ended (terminated or truncated)."""
        return self.terminated or self.truncated

    @property
    def raw_action(self) -> str:
        """Backward-compatible alias for older action-oriented naming."""
        return self.raw_response

    def to_dict(self, *, redact_inline_images: bool = True) -> dict[str, Any]:
        action = self.action.to_dict() if isinstance(self.action, ActionCall) else None
        out = {
            "step": self.step,
            "reasoning": self.reasoning,
            "action": action,
            "direct_answer": self.direct_answer,
            "raw_request": (
                _redact_inline_images(self.raw_request)
                if redact_inline_images else self.raw_request
            ),
            "raw_response": self.raw_response,
            "reward": self.reward,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "tool_success": self.tool_success,
            "validation_errors": self.validation.errors,
            "validation_warnings": self.validation.warnings,
            "elapsed": self.elapsed,
            "error": self.error,
            "tool_error": self.tool_error,
            "tool_metadata": self.tool_metadata,
            "token_logprobs": self.logprobs,
            "finish_reason": self.finish_reason,
        }
        return out


# ──────────────────────────────────────────────────────────────────────────────
# EpisodeRecord
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class EpisodeRecord:
    """Typed payload for a complete episode.

    Provides both typed attribute access and dict-style access for backward
    compatibility with code that treats results as plain dicts.

    Attributes
    ----------
    task_id : str | int
        Identifier of the task that was evaluated.
    idx : int
        Sequential index of the task within the batch.
    steps : list[StepRecord]
        Ordered list of per-step records.
    total_reward : float
        Sum of per-step rewards across the episode.
    terminated : bool
        ``True`` if the episode ended via a terminal tool call.
    truncated : bool
        ``True`` if the episode ended because the step limit was reached.
    chat : list[dict]
        Full conversation history (OpenAI-compatible message dicts).
    usage : dict[str, int]
        Aggregated LLM token usage for the episode.
    cost : dict[str, float]
        Aggregated estimated USD cost for the episode.
    elapsed : float
        Total wall-clock seconds for the episode.
    metadata : dict
        Arbitrary extra fields (task metadata, benchmark info, etc.).

    Examples
    --------
    ::

        # Typed access
        print(episode.total_reward, episode.n_steps)

        # Backward-compat dict access (for existing code)
        print(episode["reward"], episode["steps"])
    """

    task_id: str | int
    idx: int
    steps: list[StepRecord]
    total_reward: float
    terminated: bool
    truncated: bool
    chat: list[dict[str, Any]]
    usage: dict[str, int]
    cost: dict[str, float] = field(default_factory=dict)
    elapsed: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def success(self) -> bool:
        """``True`` when the total reward is > 0 (proxy for task success)."""
        return self.total_reward > 0

    @property
    def n_steps(self) -> int:
        """Number of steps recorded in this episode."""
        return len(self.steps)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(
        self,
        *,
        redact_inline_images: bool = True,
        include_usage_cost: bool = False,
    ) -> dict[str, Any]:
        payload = {
            "task_id": self.task_id,
            "idx": self.idx,
            "reward": self.total_reward,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "steps": self.n_steps,
            "elapsed": self.elapsed,
            "trajectory": [
                s.to_dict(redact_inline_images=redact_inline_images)
                for s in self.steps
            ],
            "chat": self.chat,
            "metadata": self.metadata,
        }
        if include_usage_cost:
            payload["usage"] = self.usage
            payload["cost"] = self.cost
        return payload

    # ------------------------------------------------------------------
    # Backward-compat dict-style access
    # ------------------------------------------------------------------

    # Map legacy dict keys → attribute names / computed values
    _COMPAT_KEYS: ClassVar[dict[str, str]] = {
        "reward": "total_reward",
        "steps": "n_steps",
        "trajectory": "_trajectory_dicts",
    }

    @property
    def _trajectory_dicts(self) -> list[dict[str, Any]]:
        return [s.to_dict() for s in self.steps]

    def __getitem__(self, key: str) -> Any:
        mapped = self._COMPAT_KEYS.get(key, key)
        if mapped.startswith("_") or hasattr(self, mapped):
            if mapped == "_trajectory_dicts":
                return self._trajectory_dicts
            return getattr(self, mapped)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        mapped = self._COMPAT_KEYS.get(key, key)
        return mapped == "_trajectory_dicts" or hasattr(self, mapped)

    def __iter__(self) -> Iterator[str]:
        """Iterate over the keys exposed via dict-style access."""
        return iter(self.to_dict())
