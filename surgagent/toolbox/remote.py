"""
RemoteToolbox: drop-in replacement for :class:`~surgagent.toolbox.Toolbox`
that proxies all calls to a containerised toolbox server over HTTP.

The :class:`RemoteToolbox` implements exactly the same interface as
:class:`~surgagent.toolbox.Toolbox` so the :class:`~surgagent.engine.StepEngine`
and :class:`~surgagent.core.env.SurgEnv` can use either one transparently.

Usage
-----
::

    from surgagent.toolbox.remote import RemoteToolbox

    # Point at the running container (default port 8080)
    toolbox = RemoteToolbox(base_url="http://localhost:8080")

    # Identical API to the local Toolbox
    print(toolbox.names())
    result = toolbox.dispatch("lookup", keyword="cholecystectomy")
    print(result.output)

With the environment::

    env = SurgAgentGymEnv(toolbox_url="http://localhost:8080")

Error handling
--------------
Network errors and non-2xx responses are caught and surfaced as a failed
:class:`~surgagent.toolbox.ToolResult` (``success=False, error=...``) instead
of raising — consistent with the local :class:`Toolbox` behaviour.
"""

from __future__ import annotations

from typing import Any

from surgagent.core.schema import ToolSchema
from surgagent.toolbox.base import ToolResult


class RemoteToolbox:
    """HTTP client that mirrors the :class:`~surgagent.toolbox.Toolbox` interface.

    Parameters
    ----------
    base_url:
        Base URL of the running toolbox server, e.g.
        ``"http://localhost:8080"`` or ``"http://surgagent_toolbox:8080"``
        (Docker service name).
    timeout:
        HTTP request timeout in seconds.
    """

    def __init__(self, base_url: str = "http://localhost:8080", timeout: float = 10.0) -> None:
        try:
            import requests as _requests  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "requests is required for RemoteToolbox. "
                "Install it with: pip install requests"
            ) from exc

        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._schema_cache: list[ToolSchema] | None = None

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def dispatch(self, action: str, **params: Any) -> ToolResult:
        """Execute *action* on the remote toolbox server.

        On any network or HTTP error, returns a failed :class:`ToolResult`
        rather than raising, so the agent can recover on the next step.
        """
        import requests

        try:
            resp = requests.post(
                f"{self.base_url}/execute",
                json={"action": action, "params": params},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            d = resp.json()
            return ToolResult(
                output=d.get("output"),
                success=d.get("success", False),
                terminate=d.get("terminate", False),
                metadata=d.get("metadata", {}),
                error=d.get("error", ""),
            )
        except requests.exceptions.ConnectionError:
            return ToolResult(
                success=False,
                error=f"Toolbox server unreachable at {self.base_url}.",
            )
        except requests.exceptions.Timeout:
            return ToolResult(
                success=False,
                error=f"Toolbox server timed out after {self.timeout}s.",
            )
        except requests.exceptions.HTTPError as exc:
            return ToolResult(
                success=False,
                error=f"Toolbox server returned HTTP {exc.response.status_code}.",
            )

    # ------------------------------------------------------------------
    # Schema introspection (cached)
    # ------------------------------------------------------------------

    def schemas(self) -> list[ToolSchema]:
        """Return :class:`~surgagent.core.schema.ToolSchema` for all remote tools.

        Results are cached after the first successful fetch.
        """
        if self._schema_cache is None:
            self._schema_cache = self._fetch_schemas()
        return self._schema_cache

    def _fetch_schemas(self) -> list[ToolSchema]:
        import requests

        try:
            resp = requests.get(f"{self.base_url}/tools", timeout=self.timeout)
            resp.raise_for_status()
            return [ToolSchema.from_dict(t) for t in resp.json()]
        except Exception as exc:
            raise RuntimeError(
                f"Failed to fetch tool schemas from {self.base_url}/tools: {exc}"
            ) from exc

    def invalidate_cache(self) -> None:
        """Clear the schema cache (call after the server's tool set changes)."""
        self._schema_cache = None

    # ------------------------------------------------------------------
    # Toolbox interface (mirrors local Toolbox exactly)
    # ------------------------------------------------------------------

    def names(self) -> list[str]:
        return [s.name for s in self.schemas()]

    def describe(self) -> list[dict[str, Any]]:
        return [s.to_dict() for s in self.schemas()]

    def describe_text(self) -> str:
        return "\n".join(s.to_text() for s in self.schemas())

    def get_schema(self, name: str) -> ToolSchema | None:
        return next((s for s in self.schemas() if s.name == name), None)

    def __contains__(self, name: str) -> bool:
        return any(s.name == name for s in self.schemas())

    def __len__(self) -> int:
        return len(self.schemas())

    def __repr__(self) -> str:
        return f"RemoteToolbox(base_url={self.base_url!r})"
