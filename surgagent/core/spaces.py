"""
Custom Gymnasium-compatible Space definitions for LLM-agent environments.

These spaces handle the string-based, structured nature of LLM actions and
observations, which do not fit neatly into the numeric spaces provided by
Gymnasium.

Usage
-----
    from surgagent.core.spaces import Unicode, AnyDict

    action_space = Unicode()
    observation_space = AnyDict()
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium.spaces import Space


class Unicode(Space):
    """Space of arbitrary Unicode strings.

    Suitable for action spaces where the agent emits free-form or structured
    text (e.g., a tool name or JSON command).
    """

    def __init__(self) -> None:
        super().__init__(shape=(), dtype=object)

    def sample(self, mask: Any = None) -> str:
        return ""

    def contains(self, x: Any) -> bool:
        return isinstance(x, str)

    def __repr__(self) -> str:
        return "Unicode()"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Unicode)


class AnyDict(Space):
    """Space of arbitrary Python dicts.

    Suitable for observation spaces that carry heterogeneous key-value data
    (e.g., chat history, tool outputs, goal description).
    """

    def __init__(self) -> None:
        super().__init__(shape=(), dtype=object)

    def sample(self, mask: Any = None) -> dict:
        return {}

    def contains(self, x: Any) -> bool:
        return isinstance(x, dict)

    def __repr__(self) -> str:
        return "AnyDict()"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, AnyDict)


class FloatScalar(Space):
    """Space of a single Python float."""

    def __init__(self) -> None:
        super().__init__(shape=(), dtype=np.float64)

    def sample(self, mask: Any = None) -> float:
        return float(self.np_random.uniform())

    def contains(self, x: Any) -> bool:
        return isinstance(x, (float, int))

    def __repr__(self) -> str:
        return "FloatScalar()"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FloatScalar)


class IntScalar(Space):
    """Space of a single Python int."""

    def __init__(self) -> None:
        super().__init__(shape=(), dtype=np.int64)

    def sample(self, mask: Any = None) -> int:
        return int(self.np_random.integers(0, 100))

    def contains(self, x: Any) -> bool:
        return isinstance(x, int)

    def __repr__(self) -> str:
        return "IntScalar()"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, IntScalar)


class Anything(Space):
    """Unconstrained space that accepts any Python object.

    Useful as a permissive default during prototyping.
    """

    def __init__(self) -> None:
        super().__init__(shape=(), dtype=object)

    def sample(self, mask: Any = None) -> None:
        return None

    def contains(self, x: Any) -> bool:
        return True

    def __repr__(self) -> str:
        return "Anything()"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Anything)
