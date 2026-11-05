"""
Outcome-based reward: awarded once at the end of an episode.

:class:`OutcomeReward` provides a flexible base that compares the agent's
final answer against a ground-truth value.  Subclass it and override
:meth:`score` to implement domain-specific comparison logic.

Built-in scoring strategies
----------------------------
* ``"exact"``  – exact string match after normalisation (default).
* ``"f1"``     – token-level F1 (useful for extractive answers).
* ``"binary"`` – caller provides a boolean; reward is 1.0 or 0.0.
"""

from __future__ import annotations

from typing import Any

from surgagent.reward.base import BaseReward


class OutcomeReward(BaseReward):
    """Outcome reward computed from predicted vs. ground-truth answer.

    Parameters
    ----------
    strategy : str
        Scoring strategy: ``"exact"``, ``"f1"``, or ``"binary"``.
    config : dict
        Optional configuration forwarded to :class:`BaseReward`.
    """

    def __init__(
        self,
        strategy: str = "exact",
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(config)
        if strategy not in ("exact", "f1", "binary"):
            raise ValueError(f"Unknown strategy '{strategy}'. Choose from: exact, f1, binary")
        self.strategy = strategy

    def compute(
        self,
        prediction: Any = None,
        ground_truth: Any = None,
        success: bool | None = None,
        **kwargs: Any,
    ) -> float:
        """Compute the outcome reward.

        Parameters
        ----------
        prediction:
            The agent's final answer / submitted output.
        ground_truth:
            The correct answer from the dataset.
        success:
            Explicit success flag (only used when ``strategy="binary"``).

        Returns
        -------
        float
            Reward in ``[0.0, 1.0]``.
        """
        if self.strategy == "binary":
            return 1.0 if success else 0.0

        if prediction is None or ground_truth is None:
            return 0.0

        pred_str = self._normalise(str(prediction))
        gt_str = self._normalise(str(ground_truth))

        if self.strategy == "exact":
            return 1.0 if pred_str == gt_str else 0.0

        if self.strategy == "f1":
            return self._f1(pred_str, gt_str)

        return 0.0  # unreachable but satisfies type checkers

    @staticmethod
    def _normalise(text: str) -> str:
        """Lower-case and strip leading/trailing whitespace."""
        return text.strip().lower()

    @staticmethod
    def _f1(pred: str, gt: str) -> float:
        """Token-level F1 score."""
        pred_tokens = pred.split()
        gt_tokens = gt.split()
        common = set(pred_tokens) & set(gt_tokens)
        if not common:
            return 0.0
        precision = len(common) / len(pred_tokens) if pred_tokens else 0.0
        recall = len(common) / len(gt_tokens) if gt_tokens else 0.0
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    # ------------------------------------------------------------------
    # Extension point
    # ------------------------------------------------------------------

    def score(self, prediction: Any, ground_truth: Any) -> float:
        """Override in subclasses for domain-specific scoring.

        By default delegates to :meth:`compute` with the configured strategy.
        """
        return self.compute(prediction=prediction, ground_truth=ground_truth)
