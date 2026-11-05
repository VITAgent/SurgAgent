"""
Base environment class for SurgAgentGym.

All environments must inherit from ``SurgEnv`` and implement:
  - ``_build_toolbox()``      → returns a :class:`~surgagent.toolbox.Toolbox`
  - ``_build_knowledge_base()`` → returns a :class:`~surgagent.knowledge_base.KnowledgeBase` or ``None``
  - ``_get_initial_observation()`` → returns the first observation dict
  - ``compute_outcome_reward()``   → final reward after the episode ends
  - (optionally) ``compute_step_reward()`` → per-step reward signal

The :class:`SurgEnv` follows the Gymnasium API so it is compatible with any
Gymnasium-aware tooling (vectorisation, wrappers, …).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

import gymnasium as gym

from surgagent.core.schema import ObservationSchema, RewardSpec
from surgagent.core.spaces import AnyDict, Unicode
from surgagent.engine.step_engine import StepEngine
from surgagent.utils.chat import Chat


class SurgEnv(gym.Env, ABC):
    """Abstract base class for all SurgAgentGym environments.

    Subclasses must implement the abstract methods listed below.  The public
    interface mirrors the Gymnasium ``Env`` API so existing tooling continues
    to work unchanged.

    Attributes
    ----------
    toolbox : ~surgagent.toolbox.Toolbox
        Collection of callable tools exposed to the agent.
    knowledge_base : ~surgagent.knowledge_base.KnowledgeBase | None
        Optional structured knowledge source.
    engine : ~surgagent.engine.StepEngine
        Handles multi-turn tool-calling loops within a single ``step()``.
    chat : ~surgagent.utils.Chat
        Conversation history for the current episode.
    metadata : dict
        Gymnasium-required metadata dict.
    observation_schema : ObservationSchema
        Declares the fields present in every observation dict.  Defaults to
        the five base fields; subclasses should override with
        ``ObservationSchema.with_extra(...)`` to document domain-specific fields.
    reward_spec : RewardSpec
        Describes the reward signal design for this environment.  Defaults to
        ``RewardSpec()`` (type="unknown") as a template placeholder; subclasses
        should override once the reward design is finalised.
    """

    # Subclasses may override these to declare their action/observation spaces
    # explicitly.  The defaults accept arbitrary dicts / strings which suits
    # most LLM-agent environments.
    action_space: gym.spaces.Space = Unicode()
    observation_space: gym.spaces.Space = AnyDict()

    metadata: dict[str, Any] = {"render_modes": []}

    # Environment-level schema declarations — override in subclasses
    observation_schema: ObservationSchema = ObservationSchema.base()
    reward_spec: RewardSpec = RewardSpec()

    def __init__(self, max_steps: int = 20, **kwargs: Any) -> None:
        """
        Parameters
        ----------
        max_steps:
            Maximum number of agent turns before the episode is truncated.
        **kwargs:
            Forwarded to subclass ``__init__`` if ``super().__init__()`` is
            called with extra keyword arguments.
        """
        super().__init__()
        self.max_steps = max_steps
        self._step_count: int = 0
        self._episode_start_time: float = 0.0

        self.toolbox = self._build_toolbox()
        self.knowledge_base = self._build_knowledge_base()
        self.engine = StepEngine(self.toolbox, self.knowledge_base)
        self.chat = Chat()

        # Populated at reset()
        self._current_task: Any = None

    # ------------------------------------------------------------------
    # Abstract interface – subclasses must implement these
    # ------------------------------------------------------------------

    @abstractmethod
    def _build_toolbox(self):
        """Return a configured :class:`~surgagent.toolbox.Toolbox` for this env."""

    @abstractmethod
    def _build_knowledge_base(self):
        """Return a :class:`~surgagent.knowledge_base.KnowledgeBase` or ``None``."""

    @abstractmethod
    def _get_initial_observation(self) -> dict[str, Any]:
        """Return the first observation after a reset.

        Returns
        -------
        dict
            Must include at least a ``"goal"`` key with a string task
            description.
        """

    @abstractmethod
    def compute_outcome_reward(self, info: dict[str, Any]) -> float:
        """Compute the terminal reward at the end of an episode.

        Parameters
        ----------
        info:
            The ``info`` dict from the last ``step()`` call, populated by the
            engine and subclass logic.

        Returns
        -------
        float
            Scalar reward in the range ``[0, 1]`` (binary success is fine).
        """

    # ------------------------------------------------------------------
    # Optional overrides
    # ------------------------------------------------------------------

    def compute_step_reward(
        self, obs: dict[str, Any], info: dict[str, Any]
    ) -> float:
        """Per-step reward signal (default: 0.0).

        Override to provide dense/intermediate rewards.
        """
        return 0.0

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset the environment for a new episode.

        Parameters
        ----------
        seed:
            Optional RNG seed for reproducibility.
        options:
            Optional dict that may contain a ``"task"`` key with a task
            instance to run.  If omitted the subclass ``_get_initial_observation``
            is expected to handle task selection.

        Returns
        -------
        observation : dict
        info : dict
        """
        super().reset(seed=seed)
        self._step_count = 0
        self._episode_start_time = time.time()
        self.chat = Chat()

        if options and "task" in options:
            self._current_task = self._normalise_task(options["task"])

        obs = self._get_initial_observation()
        obs = self._augment_obs(obs)

        info: dict[str, Any] = {"step": 0, "elapsed": 0.0}
        return obs, info

    def step(
        self, action: str, **params: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Execute one agent action.

        The action is dispatched to the :class:`~surgagent.engine.StepEngine`
        which resolves tool calls, updates the knowledge base, and returns
        an updated observation.

        Parameters
        ----------
        action:
            Tool name (string) that the agent wants to invoke.
        **params:
            Keyword arguments forwarded to the tool.

        Returns
        -------
        observation : dict
        reward : float
        terminated : bool
        truncated : bool
        info : dict
        """
        self._step_count += 1
        elapsed = time.time() - self._episode_start_time

        # Execute through the step engine
        result, terminated, engine_info = self.engine.execute(
            action=action,
            params=params,
            chat=self.chat,
            step=self._step_count,
        )

        truncated = self._step_count >= self.max_steps

        info: dict[str, Any] = {
            "step": self._step_count,
            "elapsed": elapsed,
            "tool_result": result,
            **engine_info,
        }

        obs = self._augment_obs(result if isinstance(result, dict) else {"output": result})

        # Reward computation
        if terminated or truncated:
            reward = self.compute_outcome_reward(info)
        else:
            reward = self.compute_step_reward(obs, info)

        return obs, reward, terminated, truncated, info

    def render(self) -> None:
        """Print the conversation history to stdout."""
        print(self.chat)

    def close(self) -> None:
        """Release any resources held by the environment."""
        if self.knowledge_base is not None:
            self.knowledge_base.close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def tool_schemas(self):
        """Return typed :class:`~surgagent.core.schema.ToolSchema` objects for all tools.

        Use this when you need the full schema objects (e.g. to build an
        OpenAI function-calling ``tools`` list).  The observation dict carries
        the serialised dict form via ``obs["available_tools"]``.
        """
        return self.toolbox.schemas()

    def _normalise_task(self, task: Any) -> Any:
        """Convert task wrapper objects into the dict payload expected by envs."""
        if isinstance(task, dict):
            return task

        to_payload = getattr(task, "to_payload", None)
        if callable(to_payload):
            return to_payload()

        data = getattr(task, "data", None)
        if isinstance(data, dict):
            payload = dict(data)
            task_id = getattr(task, "id", None)
            metadata = getattr(task, "metadata", None)
            if task_id is not None:
                payload.setdefault("id", task_id)
            if isinstance(metadata, dict) and metadata:
                payload.setdefault("metadata", dict(metadata))
            return payload

        return task

    def _augment_obs(self, base_obs: dict[str, Any]) -> dict[str, Any]:
        """Merge engine-level metadata into every observation.

        ``available_tools`` is a list of serialised
        :class:`~surgagent.core.schema.ToolSchema` dicts so agents can
        reconstruct typed schema objects if needed via
        ``ToolSchema.from_dict(t)``.
        """
        return {
            **base_obs,
            "chat_messages": self.chat.messages,
            "step": self._step_count,
            "elapsed_time": time.time() - self._episode_start_time,
            "available_tools": self.toolbox.describe(),  # list[dict] (serialised ToolSchema)
        }
