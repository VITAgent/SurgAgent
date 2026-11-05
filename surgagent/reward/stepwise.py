"""
Step-wise reward: per-action reward for dense training signal.

:class:`StepwiseReward` awards a small scalar after each agent action.
Override :meth:`compute` to implement your shaping logic, for example:

* Penalise repeated tool calls (redundancy penalty).
* Reward progress towards the goal (progress bonus).
* Penalise actions that consume expensive resources.

The step-wise reward is *summed* or *discounted-summed* by the runner; the
outcome reward at episode end is always the primary evaluation metric.
"""

from __future__ import annotations

from typing import Any

from surgagent.reward.base import BaseReward


class StepwiseReward(BaseReward):
    """Step-wise reward with built-in shaping options.

    Parameters
    ----------
    step_penalty : float
        Small negative reward for each additional step (encourages efficiency).
    error_penalty : float
        Additional negative reward when a tool call returns ``success=False``.
    config : dict
        Optional configuration forwarded to :class:`BaseReward`.
    """

    def __init__(
        self,
        step_penalty: float = -0.01,
        error_penalty: float = -0.05,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(config)
        self.step_penalty = step_penalty
        self.error_penalty = error_penalty

    def compute(
        self,
        obs: dict[str, Any] | None = None,
        info: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> float:
        """Compute the per-step reward.

        Parameters
        ----------
        obs:
            Current observation dict (after the tool call).
        info:
            Step info dict from the engine (includes ``tool_success``).

        Returns
        -------
        float
            Reward for this step.
        """
        reward = self.step_penalty

        if info is not None and not info.get("tool_success", True):
            reward += self.error_penalty

        return reward
