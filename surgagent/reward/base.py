"""
Abstract base class for reward modules.

SurgAgentGym supports two reward paradigms:

* **Outcome reward** – a single scalar awarded at episode end based on final
  answer quality (e.g., exact-match accuracy, clinical correctness).
* **Step-wise reward** – a scalar awarded after each tool call, enabling
  denser training signal (e.g., penalise redundant queries, reward progress).

Both paradigms share the same interface; environments are free to use one or
both.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseReward(ABC):
    """Abstract base for all reward modules.

    Parameters
    ----------
    config : dict
        Optional configuration dict (thresholds, weighting, …).
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}

    @abstractmethod
    def compute(self, **kwargs: Any) -> float:
        """Compute and return a scalar reward.

        Subclasses define the specific signature in their docstrings.
        """

    def __call__(self, **kwargs: Any) -> float:
        return self.compute(**kwargs)
