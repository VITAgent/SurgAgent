"""
Toolbox: a registry of tools available in an environment.

The :class:`Toolbox` is constructed once per environment (in
``SurgEnv._build_toolbox()``) and injected into the
:class:`~surgagent.engine.StepEngine`.  The agent receives a human-readable
description of all available tools at the start of each episode.

Example
-------
Build a toolbox::

    from surgagent.toolbox import Toolbox
    from myenvs.tools import SearchTool, SubmitTool

    toolbox = Toolbox()
    toolbox.register(SearchTool())
    toolbox.register(SubmitTool())
"""

from __future__ import annotations

from typing import Any

from surgagent.core.schema import ToolSchema
from surgagent.toolbox.base import BaseTool, ToolResult


class Toolbox:
    """Container and dispatcher for :class:`~surgagent.toolbox.BaseTool` instances.

    Tools are keyed by their ``name`` attribute.  The step engine calls
    :meth:`dispatch` to route action strings to the appropriate tool.
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, tool: BaseTool) -> "Toolbox":
        """Register a tool instance.

        Parameters
        ----------
        tool:
            A :class:`BaseTool` instance.  Its ``name`` attribute is used as
            the lookup key.

        Returns
        -------
        Toolbox
            Self, to allow chaining: ``toolbox.register(A()).register(B())``.

        Raises
        ------
        ValueError
            If a tool with the same name is already registered.
        """
        if tool.name in self._tools:
            raise ValueError(
                f"Tool '{tool.name}' is already registered. "
                "Use toolbox.replace() to overwrite."
            )
        self._tools[tool.name] = tool
        return self

    def replace(self, tool: BaseTool) -> "Toolbox":
        """Register or overwrite a tool (no duplicate check)."""
        self._tools[tool.name] = tool
        return self

    def unregister(self, name: str) -> "Toolbox":
        """Remove a tool by name."""
        self._tools.pop(name, None)
        return self

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def dispatch(self, action: str, **params: Any) -> ToolResult:
        """Execute the tool identified by *action* with *params*.

        Parameters
        ----------
        action:
            Tool name as emitted by the agent.
        **params:
            Keyword arguments forwarded to ``tool.execute()``.

        Returns
        -------
        ToolResult
            If *action* is unknown, returns a failed result with an error
            message instead of raising – this gives the agent a chance to
            recover.
        """
        if action not in self._tools:
            return ToolResult(
                output=None,
                success=False,
                error=(
                    f"Unknown tool '{action}'. "
                    f"Available tools: {self.names()}"
                ),
            )
        return self._tools[action].execute(**params)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def names(self) -> list[str]:
        """Return all registered tool names."""
        return list(self._tools.keys())

    def schemas(self) -> list[ToolSchema]:
        """Return a :class:`~surgagent.core.schema.ToolSchema` for every tool.

        This is the canonical introspection method used by agents (for prompt
        building) and the step engine (for param validation).
        """
        return [tool.tool_schema for tool in self._tools.values()]

    def describe(self) -> list[dict[str, Any]]:
        """Return serialised tool schemas as plain dicts (for observations)."""
        return [s.to_dict() for s in self.schemas()]

    def describe_text(self) -> str:
        """Return a formatted text description of all tools (for debugging)."""
        return "\n".join(s.to_text() for s in self.schemas())

    def get_schema(self, name: str) -> ToolSchema | None:
        """Return the :class:`~surgagent.core.schema.ToolSchema` for *name*, or ``None``."""
        tool = self._tools.get(name)
        return tool.tool_schema if tool else None

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __repr__(self) -> str:
        return f"Toolbox({self.names()})"
