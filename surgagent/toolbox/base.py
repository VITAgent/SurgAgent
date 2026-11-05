"""
Base classes for SurgAgentGym tools.

A *tool* is a callable unit of capability that the agent can invoke during an
episode.  Each tool:

* Declares its interface via a list of :class:`~surgagent.core.schema.ParameterSchema`
  objects — the **single source of truth** for what the tool accepts.
* Implements :meth:`execute` which runs the actual logic and returns a
  :class:`ToolResult`.

The :attr:`tool_schema` property assembles the class-level attributes into a
:class:`~surgagent.core.schema.ToolSchema` that is consumed by:

* The **prompt builder** in :class:`~surgagent.agents.base.BaseAgent` —
  to describe the tool to the LLM.
* The **step engine** in :class:`~surgagent.engine.step_engine.StepEngine` —
  to validate params before dispatch.
* The **observation** in :class:`~surgagent.core.env.SurgEnv` —
  ``available_tools`` key carries serialised schemas.

Example
-------
::

    from surgagent.toolbox.base import BaseTool, ToolResult
    from surgagent.core.schema import ParameterSchema

    class SearchTool(BaseTool):
        name        = "search"
        description = "Search the knowledge base for a query."
        parameters  = [
            ParameterSchema(
                name="query",
                type="string",
                description="Search query string.",
                required=True,
            )
        ]

        def execute(self, query: str) -> ToolResult:
            results = self.kb.query(query)
            return ToolResult(output=results)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from surgagent.core.schema import ParameterSchema, ToolSchema


@dataclass
class ToolResult:
    """Return value of a tool execution.

    Attributes
    ----------
    output : Any
        The primary output of the tool (string, dict, list, …).
    success : bool
        Whether the tool executed without error.
    terminate : bool
        If ``True`` the step engine marks the episode as terminated.
        Use this for tools that signal task completion (e.g. ``submit``).
    metadata : dict
        Optional extra information (latency, provenance, …).
    error : str
        Human-readable error message when ``success=False``.
    """

    output: Any = None
    success: bool = True
    terminate: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "output": self.output,
            "success": self.success,
            "terminate": self.terminate,
            "metadata": self.metadata,
            "error": self.error,
        }


class BaseTool(ABC):
    """Abstract base class for all SurgAgentGym tools.

    Subclasses must set three class-level attributes and implement
    :meth:`execute`.

    Class Attributes
    ----------------
    name : str
        Unique tool identifier — the action string the agent sends.
    description : str
        LLM-readable description of what the tool does.
    parameters : list[ParameterSchema]
        Ordered list of :class:`~surgagent.core.schema.ParameterSchema`
        objects describing every accepted parameter.
    """

    name: str = ""
    description: str = ""
    parameters: list[ParameterSchema] = []

    def __init__(self, knowledge_base=None, **kwargs: Any) -> None:
        """
        Parameters
        ----------
        knowledge_base :
            Optional reference to the environment's knowledge base; tools
            can query it via ``self.kb``.
        """
        self.kb = knowledge_base

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    @property
    def tool_schema(self) -> ToolSchema:
        """Assemble and return the :class:`~surgagent.core.schema.ToolSchema`."""
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters=list(self.parameters),
        )

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    @abstractmethod
    def execute(self, **params: Any) -> ToolResult:
        """Run the tool with the provided parameters.

        Parameters
        ----------
        **params :
            Keyword arguments matching the tool's ``parameters`` schema.

        Returns
        -------
        ToolResult
        """

    def __call__(self, **params: Any) -> ToolResult:
        return self.execute(**params)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
