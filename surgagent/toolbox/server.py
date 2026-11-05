"""
Toolbox HTTP server.

Wraps a :class:`~surgagent.toolbox.Toolbox` as a FastAPI application so that
tools can run inside a Docker container and be called over the network.

API
---
``GET  /health``
    Liveness probe — returns ``{"status": "ok", "tools": [...tool names...]}``.

``GET  /tools``
    Returns the full list of serialised :class:`~surgagent.core.schema.ToolSchema`
    dicts (same payload as ``obs["available_tools"]``).

``POST /execute``
    Execute a single tool call.

    Request body::

        {"action": "lookup", "params": {"keyword": "cholecystectomy"}}

    Response body (serialised :class:`~surgagent.toolbox.ToolResult`)::

        {"output": "...", "success": true, "terminate": false,
         "metadata": {}, "error": ""}

Usage
-----
Start from an entrypoint script::

    import uvicorn
    from surgagent.toolbox.server import create_app
    from surgagent.toolbox.toolbox import Toolbox
    # ... register tools ...
    app = create_app(toolbox)
    uvicorn.run(app, host="0.0.0.0", port=8080)

Or via the CLI shortcut installed by the package::

    surgagent-toolbox-server          # uses default SurgKnow tools
    surgagent-toolbox-server --port 9000
"""

from __future__ import annotations

from typing import Any

from surgagent.toolbox.toolbox import Toolbox


def create_app(toolbox: Toolbox):
    """Return a FastAPI application that exposes *toolbox* over HTTP.

    Parameters
    ----------
    toolbox:
        A fully configured :class:`~surgagent.toolbox.Toolbox` instance.
        All tool instances must already be registered before calling this.

    Returns
    -------
    fastapi.FastAPI
    """
    try:
        from fastapi import FastAPI
        from pydantic import BaseModel
    except ImportError as exc:
        raise ImportError(
            "FastAPI and pydantic are required for the toolbox server. "
            "Install them with: pip install \"surgagent[server]\""
        ) from exc

    app = FastAPI(
        title="SurgAgentGym Toolbox Server",
        description=(
            "HTTP interface for SurgAgentGym tools. "
            "The environment's RemoteToolbox connects to this service."
        ),
        version="0.1.0",
    )

    class ExecuteRequest(BaseModel):
        action: str
        params: dict[str, Any] = {}

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Liveness probe."""
        return {"status": "ok", "tools": toolbox.names()}

    @app.get("/tools")
    def list_tools() -> list[dict[str, Any]]:
        """Return serialised ToolSchema for all registered tools."""
        return toolbox.describe()

    @app.post("/execute")
    def execute(req: ExecuteRequest) -> dict[str, Any]:
        """Execute a tool call and return the serialised ToolResult."""
        result = toolbox.dispatch(req.action, **req.params)
        return result.to_dict()

    return app
