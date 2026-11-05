"""
Step engine: the core multi-turn tool-calling loop.

The :class:`StepEngine` sits between the environment and the toolbox.  On each
call to ``SurgEnv.step(action, **params)`` it:

1. **Validates** the action name and parameters against the registered
   :class:`~surgagent.core.schema.ToolSchema` — this is where the orchestration
   schema is enforced before any tool code runs.
2. Dispatches the call to the appropriate :class:`~surgagent.toolbox.BaseTool`.
3. Updates the :class:`~surgagent.utils.Chat` history with the tool result.
4. Returns the structured result, a termination flag, and diagnostic metadata
   (including the full :class:`~surgagent.core.schema.ValidationResult`).

Validation contract
-------------------
* Unknown tool name → ``ToolResult(success=False)`` with a clear error; the
  agent can recover on the next step.
* Missing required params → same — soft failure, not an exception.
* Type mismatch → soft failure with a descriptive message.
* Unknown extra params → warning recorded in ``info["validation_warnings"]``,
  execution proceeds (permissive by default; set ``strict=True`` to block).
"""

from __future__ import annotations

import traceback
from typing import Any

from surgagent.core.schema import ValidationResult
from surgagent.toolbox.toolbox import Toolbox
from surgagent.toolbox.base import ToolResult
from surgagent.utils.chat import Chat


class StepEngine:
    """Dispatches agent actions to tools, validates schemas, updates chat.

    Parameters
    ----------
    toolbox :
        The environment's :class:`~surgagent.toolbox.Toolbox`.
    knowledge_base :
        Optional KB reference (not used by the engine directly, kept for
        future middleware hooks).
    strict :
        If ``True``, unexpected extra parameters also count as hard errors and
        prevent tool execution.  Default ``False`` (permissive).
    """

    def __init__(self, toolbox: Toolbox, knowledge_base=None, strict: bool = False) -> None:
        self.toolbox = toolbox
        self.kb = knowledge_base
        self.strict = strict

    def execute(
        self,
        action: str,
        params: dict[str, Any],
        chat: Chat,
        step: int = 0,
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        """Validate and execute a single agent action.

        Parameters
        ----------
        action :
            Tool name to invoke.
        params :
            Parameters forwarded to the tool.
        chat :
            Current episode conversation log; updated in-place.
        step :
            Current step index (for logging).

        Returns
        -------
        result_dict : dict
            Observation fragment with ``action``, ``output``, ``success``,
            ``error`` keys.
        terminated : bool
            ``True`` if the tool flagged episode termination.
        info : dict
            Diagnostic metadata including ``validation`` key with
            :class:`~surgagent.core.schema.ValidationResult`.
        """
        action_text = f"[Tool call] {action}({', '.join(f'{k}={v!r}' for k, v in params.items())})"
        chat.add_message(role="assistant", content=action_text)

        # ── 1. Unknown tool check ─────────────────────────────────────
        if action not in self.toolbox:
            tool_result = ToolResult(
                output=None,
                success=False,
                error=(
                    f"Unknown tool '{action}'. "
                    f"Available: {self.toolbox.names()}"
                ),
            )
            validation = ValidationResult(
                errors=[f"Tool '{action}' is not registered in the toolbox."]
            )
            return self._build_outcome(
                action, params, tool_result, validation, chat, step
            )

        # ── 2. Schema validation ──────────────────────────────────────
        schema = self.toolbox.get_schema(action)
        validation: ValidationResult = schema.validate_params(params)

        # In strict mode treat warnings (extra params) as errors too
        if self.strict and validation.warnings:
            validation.errors.extend(validation.warnings)
            validation.warnings.clear()

        if not validation.ok:
            tool_result = ToolResult(
                output=None,
                success=False,
                error=f"Schema validation failed:\n{validation}",
            )
            return self._build_outcome(
                action, params, tool_result, validation, chat, step
            )

        # ── 3. Dispatch ───────────────────────────────────────────────
        # Strip undeclared params so they don't cause a TypeError in execute().
        # (They've already been noted as warnings in the ValidationResult.)
        declared = {p.name for p in schema.parameters}
        clean_params = {k: v for k, v in params.items() if k in declared}

        try:
            tool_result = self.toolbox.dispatch(action, **clean_params)
        except Exception:  # noqa: BLE001
            tool_result = ToolResult(
                output=None,
                success=False,
                error=f"Unhandled exception in tool '{action}':\n{traceback.format_exc()}",
            )

        return self._build_outcome(action, params, tool_result, validation, chat, step)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_outcome(
        self,
        action: str,
        params: dict[str, Any],
        tool_result: ToolResult,
        validation: ValidationResult,
        chat: Chat,
        step: int,
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        # Update chat
        if tool_result.success:
            chat.add_message(role="tool", content=f"[{action}] {tool_result.output}")
        else:
            chat.add_message(role="tool", content=f"[{action}] ERROR: {tool_result.error}")

        result_dict: dict[str, Any] = {
            "action": action,
            "params": params,
            "output": tool_result.output,
            "success": tool_result.success,
            "error": tool_result.error,
        }
        action_hint = tool_result.metadata.get("action_hint")
        if action_hint:
            result_dict["action_hint"] = action_hint

        info: dict[str, Any] = {
            "tool": action,
            "tool_params": params,
            "tool_success": tool_result.success,
            "tool_metadata": tool_result.metadata,
            "validation": validation,
            "validation_errors": validation.errors,
            "validation_warnings": validation.warnings,
            "step": step,
        }

        return result_dict, tool_result.terminate, info
