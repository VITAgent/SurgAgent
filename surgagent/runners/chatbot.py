"""
CLI chatbot runner: interactive single-case handling in the terminal.

The :class:`ChatbotRunner` lets a human or a single-shot agent explore a task
interactively through the command line.  It is useful for:

* Manual debugging of a new environment.
* Demonstrating the environment to collaborators.
* Collecting human trajectory data.

        In *human* mode the user types tool actions or a direct answer at the prompt.
In *agent* mode the configured agent drives the episode while the human
watches the turn-by-turn output.

Example (human mode)
--------------------
::

    from surgagent.runners.chatbot import ChatbotRunner
    import surgagent

    env = surgagent.make("SurgAgentGym/MyEnv-v0")
    runner = ChatbotRunner(env=env)
    runner.run(task=my_task)

Example (agent mode)
--------------------
::

    from surgagent.runners.chatbot import ChatbotRunner
    from surgagent.agents import OpenAIAgent
    import surgagent

    env = surgagent.make("SurgAgentGym/MyEnv-v0")
    agent = OpenAIAgent(config={"model": "gpt-4o"})
    runner = ChatbotRunner(env=env, agent=agent)
    runner.run(task=my_task)
"""

from __future__ import annotations

import json
from typing import Any

from surgagent.utils.logging import get_logger

logger = get_logger(__name__)

_DIVIDER = "─" * 70


class ChatbotRunner:
    """Interactive CLI runner for a single task episode.

    Parameters
    ----------
    env:
        A :class:`~surgagent.core.env.SurgEnv` instance.
    agent:
        Optional :class:`~surgagent.agents.base.BaseAgent`.  When ``None``
        the runner operates in *human* mode.
    show_chat:
        If ``True``, print the full conversation after each step.
    """

    def __init__(self, env, agent=None, show_chat: bool = False) -> None:
        self.env = env
        self.agent = agent
        self.show_chat = show_chat

    def run(self, task: Any = None) -> dict[str, Any]:
        """Run one interactive episode.

        Parameters
        ----------
        task:
            Optional task instance forwarded to ``env.reset()``.

        Returns
        -------
        dict
            Summary with ``reward``, ``steps``, ``terminated``, ``truncated``.
        """
        options = {"task": task} if task is not None else None
        obs, _info = self.env.reset(options=options)

        self._print_header(obs)

        total_reward = 0.0
        step = 0

        while True:
            print(f"\n{_DIVIDER}")

            if self.agent is not None:
                env_input, params = self._agent_turn(obs)
            else:
                env_input, params = self._human_turn(obs)

            if env_input is None:
                print("Exiting episode.")
                break

            obs, reward, terminated, truncated, info = self.env.step(env_input, **params)
            total_reward += reward
            step += 1

            self._print_step(step, env_input, params, obs, reward, info)

            if self.show_chat:
                print("\n[Chat history]")
                print(self.env.chat)

            if terminated:
                print(f"\n{'='*70}")
                print("  Episode TERMINATED (task complete).")
                print(f"  Total reward: {total_reward:.4f}")
                print(f"{'='*70}")
                break
            if truncated:
                print(f"\n{'='*70}")
                print(f"  Episode TRUNCATED after {step} steps.")
                print(f"  Total reward: {total_reward:.4f}")
                print(f"{'='*70}")
                break

        return {
            "reward": total_reward,
            "steps": step,
            "terminated": terminated if "terminated" in dir() else False,
            "truncated": truncated if "truncated" in dir() else False,
        }

    # ------------------------------------------------------------------
    # Human / agent turn helpers
    # ------------------------------------------------------------------

    def _human_turn(self, obs: dict[str, Any]) -> tuple[str | None, dict]:
        """Prompt the human for a tool action or a direct answer."""
        tools = obs.get("available_tools", [])
        if tools:
            print("\nAvailable tools:")
            for t in tools:
                print(f"  • {t['name']}: {t.get('description', '')}")
        else:
            print("\nNo tools available. Enter a final answer directly.")
            answer = input("  answer> ").strip()
            if answer.lower() in ("quit", "q", "exit"):
                return None, {}
            return answer, {}

        print("\nEnter action (or 'quit' to exit):")
        action = input("  action> ").strip()
        if action.lower() in ("quit", "q", "exit"):
            return None, {}

        params_str = input("  params (JSON or blank)> ").strip()
        if params_str:
            try:
                params = json.loads(params_str)
            except json.JSONDecodeError:
                print("  [Warning] Could not parse params JSON; using empty params.")
                params = {}
        else:
            params = {}

        return action, params

    def _agent_turn(self, obs: dict[str, Any]) -> tuple[str | None, dict]:
        """Let the agent choose a tool action or a direct answer."""
        response = self.agent.act(obs)
        if obs.get("available_tools"):
            print(f"\n[Agent] action={response.action!r}  params={response.params}")
        else:
            print(f"\n[Agent] answer={response.parsed_text!r}")
        if response.is_error:
            print(f"  [Agent parse error] {response.error}")
            return None, {}
        return response.env_action, response.params

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _print_header(obs: dict[str, Any]) -> None:
        print(f"\n{'='*70}")
        print("  SurgAgentGym – Interactive Episode")
        print(f"{'='*70}")
        goal = obs.get("goal", "(no goal set)")
        print(f"\nGoal:\n  {goal}\n")
        if not obs.get("available_tools"):
            print("Mode: no-tool direct answer\n")

    @staticmethod
    def _print_step(
        step: int,
        env_input: str,
        params: dict,
        obs: dict[str, Any],
        reward: float,
        info: dict[str, Any],
    ) -> None:
        if info.get("tool") is None:
            print(f"\n[Step {step}]  answer={env_input!r}  reward={reward:.4f}")
        else:
            print(f"\n[Step {step}]  action={env_input!r}  reward={reward:.4f}")
        if params:
            print(f"  params: {params}")
        output = obs.get("output")
        if output is not None:
            output_str = str(output)
            if len(output_str) > 500:
                output_str = output_str[:500] + "…"
            print(f"  output: {output_str}")
        if obs.get("error"):
            print(f"  error:  {obs['error']}")
