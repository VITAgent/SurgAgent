"""
Environment registry for SurgAgentGym.

Provides a lightweight ``register`` / ``make`` / ``spec`` API that mirrors
Gymnasium's own registry so users can write:

    import surgagent
    env = surgagent.make("SurgAgentGym/ExampleEnv-v0")

Environments are identified by strings in the format:
    [namespace/]<EnvName>-v<version>

Example
-------
Register a new environment::

    from surgagent.core.registry import register
    register(
        id="SurgAgentGym/MyEnv-v0",
        entry_point="mypackage.envs:MyEnv",
        max_steps=30,
    )

Then instantiate it::

    import surgagent
    env = surgagent.make("SurgAgentGym/MyEnv-v0")
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class EnvSpec:
    """Specification record stored in the registry for each environment."""

    id: str
    entry_point: str | Callable
    max_steps: int = 20
    kwargs: dict[str, Any] = field(default_factory=dict)

    def make(self, **override_kwargs: Any):
        """Instantiate the environment described by this spec."""
        kwargs = {**self.kwargs, **override_kwargs}
        if "max_steps" not in kwargs:
            kwargs["max_steps"] = self.max_steps

        entry = self.entry_point
        if isinstance(entry, str):
            module_path, cls_name = entry.rsplit(":", 1)
            module = importlib.import_module(module_path)
            cls = getattr(module, cls_name)
        elif callable(entry):
            cls = entry
        else:
            raise ValueError(f"entry_point must be a string or callable, got {type(entry)}")

        return cls(**kwargs)


class Registry:
    """Central store for all registered :class:`EnvSpec` instances."""

    def __init__(self) -> None:
        self._envs: dict[str, EnvSpec] = {}

    def register(
        self,
        id: str,
        entry_point: str | Callable,
        max_steps: int = 20,
        **kwargs: Any,
    ) -> None:
        """Register a new environment.

        Parameters
        ----------
        id:
            Unique identifier in the form ``[namespace/]EnvName-v<version>``.
        entry_point:
            Either a dotted import path (``"module.path:ClassName"``) or a
            direct callable (the class itself).
        max_steps:
            Default maximum steps per episode.
        **kwargs:
            Additional keyword arguments forwarded to the environment
            constructor.
        """
        if id in self._envs:
            raise ValueError(f"Environment '{id}' is already registered.")
        self._envs[id] = EnvSpec(id=id, entry_point=entry_point, max_steps=max_steps, kwargs=kwargs)

    def make(self, id: str, **override_kwargs: Any):
        """Instantiate a registered environment by id."""
        if id not in self._envs:
            raise KeyError(
                f"Environment '{id}' not found. "
                f"Available: {list(self._envs.keys())}"
            )
        return self._envs[id].make(**override_kwargs)

    def spec(self, id: str) -> EnvSpec:
        """Return the :class:`EnvSpec` for a registered environment."""
        if id not in self._envs:
            raise KeyError(f"Environment '{id}' not found.")
        return self._envs[id]

    def __contains__(self, id: str) -> bool:
        return id in self._envs

    def __iter__(self):
        return iter(self._envs.values())

    def __len__(self) -> int:
        return len(self._envs)


# Module-level singleton
registry = Registry()


def register(id: str, entry_point: str | Callable, max_steps: int = 20, **kwargs: Any) -> None:
    """Register an environment in the global registry. See :class:`Registry`."""
    registry.register(id=id, entry_point=entry_point, max_steps=max_steps, **kwargs)


def make(id: str, **kwargs: Any):
    """Instantiate an environment from the global registry. See :class:`Registry`."""
    return registry.make(id=id, **kwargs)


def spec(id: str) -> EnvSpec:
    """Retrieve an :class:`EnvSpec` from the global registry."""
    return registry.spec(id=id)
