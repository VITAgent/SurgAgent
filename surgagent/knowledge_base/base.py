"""
Base class for SurgAgentGym knowledge bases.

A *knowledge base* (KB) is an optional, queryable data source attached to the
environment.  It could be a document store, a database, an image repository,
a surgical atlas, or any other structured/unstructured information store.

The KB is accessible to tools via ``tool.kb`` and can also be queried directly
from the environment's reward logic.

Design contract
---------------
* :meth:`setup` is called once when the environment is first initialised.
  Use it to load data, connect to databases, spin up containers, etc.
* :meth:`reset` is called at the start of each episode; use it to clear
  episode-specific caches without reloading expensive assets.
* :meth:`query` is the primary retrieval interface.
* :meth:`close` releases any held resources (connections, file handles, …).

Example
-------
Implement a simple in-memory document KB::

    from surgagent.knowledge_base.base import BaseKnowledgeBase

    class DocumentKB(BaseKnowledgeBase):
        def setup(self):
            self._docs = load_documents(self.config.get("data_path"))

        def reset(self):
            pass  # stateless

        def query(self, query: str, top_k: int = 5):
            return self._docs.search(query, top_k=top_k)

        def close(self):
            pass
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseKnowledgeBase(ABC):
    """Abstract base class for SurgAgentGym knowledge bases.

    Attributes
    ----------
    config : dict
        Configuration dict passed at construction time (data paths,
        connection strings, retrieval parameters, etc.).
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = config or {}
        self.setup()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @abstractmethod
    def setup(self) -> None:
        """Initialise the KB (load data, open connections, etc.).

        Called once during ``__init__``.
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset any episode-specific state.

        Called by ``SurgEnv.reset()`` at the start of every episode.  Do NOT
        reload expensive assets here; use :meth:`setup` for that.
        """

    @abstractmethod
    def query(self, query: Any, **kwargs: Any) -> Any:
        """Retrieve information from the knowledge base.

        Parameters
        ----------
        query:
            The query object – typically a string but may be an embedding,
            structured filter dict, or other domain-specific type.
        **kwargs:
            Additional retrieval parameters (``top_k``, ``filters``, …).

        Returns
        -------
        Any
            Query result in the format most useful for the environment/tools.
        """

    def close(self) -> None:
        """Release any resources (override if needed)."""

    # ------------------------------------------------------------------
    # Extended retrieval API (optional — override in subclasses)
    # ------------------------------------------------------------------

    def search(
        self,
        query: Any,
        *,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
        return_level: str = "summary",
        **kwargs: Any,
    ) -> Any:
        """Structured search returning typed results.

        Subclasses that support rich retrieval (e.g. :class:`SurgKnowKB`)
        override this method.  The default raises ``NotImplementedError``
        so callers can fall back to :meth:`query`.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement search(); use query() instead."
        )

    def get(self, unit_id: str) -> Any:
        """Retrieve a single item by its identifier.

        Subclasses that support direct ID-based retrieval override this.
        The default raises ``NotImplementedError``.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement get()."
        )

    # ------------------------------------------------------------------
    # Optional helpers
    # ------------------------------------------------------------------

    def info(self) -> dict[str, Any]:
        """Return a summary dict for logging / debugging."""
        return {"type": self.__class__.__name__, "config": self.config}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(config={self.config})"
