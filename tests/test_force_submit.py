"""Unit tests for the force-submit window + schema refresh.

Without firing any slurm jobs, verifies:

1. ``_augment_obs`` narrows ``obs["available_tools"]`` to only ``submit`` in
   the last K steps. This narrowing is the *source* for both channels below.
2. ``BaseAgent.act`` rebuilds ``_tool_schemas`` from the current obs every
   step, so the contract's token-level schema (xgrammar / function calling)
   sees the narrowed tool list — this is the primary, enforceable channel.
   For text-only contracts the narrowing also surfaces through
   ``_obs_to_text`` as an auxiliary prompt cue.
3. End-to-end: after the narrowing kicks in, the schema emitted to vLLM
   only allows the ``submit`` action — regardless of what the model
   would prefer.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import envs  # noqa: F401 - register envs
from surgagent.agents.base import BaseAgent, AgentResponse
from surgagent.agents.structured_output.base import LLMResponse
from surgagent.agents.structured_output.vllm import VLLMGuidedContract
from surgagent.core.schema import ParameterSchema, ToolSchema


def _actions_allowed_by(schema: dict) -> list[str]:
    """Pull the action enum out of a guided_json step schema."""
    ac = schema["properties"]["action_call"]
    if "anyOf" in ac:
        return [b["properties"]["action"]["const"] for b in ac["anyOf"]]
    act = ac["properties"]["action"]
    if "const" in act:
        return [act["const"]]
    if "enum" in act:
        return list(act["enum"])
    return []


def _perceive_schema_dict() -> dict:
    return ToolSchema(
        name="perceive",
        description="propose regions",
        parameters=[ParameterSchema(name="frame", type="string", required=False)],
    ).to_dict()


def _submit_schema_dict() -> dict:
    ts = ToolSchema(
        name="submit",
        description="submit answer",
        parameters=[ParameterSchema(name="answer", type="any", required=True)],
    )
    ts.params_schema_override = {
        "type": "object",
        "properties": {"answer": {"type": "array", "items": {"type": "string"}}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    return ts.to_dict()


class _StubAgent(BaseAgent):
    """Minimal BaseAgent that records schemas and returns canned responses."""

    def __init__(self):
        super().__init__(config={"n_retries": 1}, contract=VLLMGuidedContract())
        self.captured_schemas: list[dict] = []
        # canned response: always emit a submit to cleanly end episodes
        self._response_content = '{"action_call": {"action": "submit", "params": {"answer": ["grasper"]}}}'

    def _call_llm(self, messages, **extra):
        # Capture the guided_json schema sent with each call
        guided = extra.get("extra_body", {}).get("guided_json")
        if guided is not None:
            self.captured_schemas.append(guided)
        return LLMResponse(content=self._response_content), {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }


def test_force_submit_narrows_available_tools_in_obs():
    """_augment_obs drops perceive from available_tools in force window."""
    from envs.surgagentgym.env import SurgAgentGymEnv, FORCE_SUBMIT_WINDOW

    env = SurgAgentGymEnv()
    env._step_count = env.max_steps - 1  # one step left, inside window
    obs = env._augment_obs({"output": None})
    names = [t["name"] for t in obs.get("available_tools", [])]
    assert names == ["submit"], f"expected submit-only, got {names}"
    assert obs["force_submit"]["active"] is True


def test_force_submit_outside_window_keeps_all_tools():
    """Step 0 (well before window) keeps the full tool list."""
    from envs.surgagentgym.env import SurgAgentGymEnv

    env = SurgAgentGymEnv()
    env._step_count = 0
    obs = env._augment_obs({"output": None})
    names = {t["name"] for t in obs.get("available_tools", [])}
    assert "submit" in names
    # condition C0 registers perceive + submit; expect both present
    assert "perceive" in names
    assert obs.get("force_submit", {}).get("active", False) is False


def test_agent_schema_refreshes_each_step():
    """BaseAgent.act rebuilds _tool_schemas from obs every turn."""
    agent = _StubAgent()

    # Step 0: both tools available
    obs_full = {
        "task": "detect tools",
        "available_tools": [_perceive_schema_dict(), _submit_schema_dict()],
        "metadata": {"task": "tool_detection"},
    }
    agent.act(obs_full)
    assert len(agent.captured_schemas) == 1
    assert set(_actions_allowed_by(agent.captured_schemas[0])) == {"perceive", "submit"}

    # Step 1 (force-submit window active): only submit in available_tools
    obs_forced = {
        "task": "detect tools",
        "available_tools": [_submit_schema_dict()],
        "metadata": {"task": "tool_detection"},
        "force_submit": {"active": True, "remaining_steps": 1},
    }
    agent.act(obs_forced)
    assert len(agent.captured_schemas) == 2
    allowed = _actions_allowed_by(agent.captured_schemas[1])
    assert allowed == ["submit"], (
        "Force-submit window should reduce the xgrammar action enum to "
        f"['submit']; got {allowed}. Schema cache was not refreshed."
    )


def test_force_submit_prompt_only_when_active():
    """force_submit metadata with active=False should not emit MUST-submit cue."""
    agent = _StubAgent()
    obs = {
        "output": "perceive budget exhausted; retrieve still available",
        "available_tools": [_submit_schema_dict()],
        "force_submit": {
            "active": False,
            "remaining_steps": 10,
            "reason": "perceive budget exhausted; retrieve still available.",
        },
        "step": 2,
    }

    text = agent._obs_to_text(obs)

    assert "Force submit: you MUST call `submit` now" not in text
    assert "Available tools: submit" in text


def test_action_hint_renders_after_tool_error():
    agent = _StubAgent()
    obs = {
        "error": "Repeated perceive call rejected.",
        "action_hint": (
            "Do not call perceive(frame='current', granularity='coarse') "
            "again. Allowed next choices: perceive(frame='current', "
            "granularity='fine'), submit."
        ),
        "available_tools": [_perceive_schema_dict(), _submit_schema_dict()],
        "step": 1,
    }

    text = agent._obs_to_text(obs)

    assert "Last tool error: Repeated perceive call rejected." in text
    assert "Action hint: Do not call perceive" in text


def test_no_tool_still_works_across_steps():
    """Full-tools obs re-entered after force window still allows full set.

    This guards against an accidental regression where the refresh might
    leak state (e.g. use a stale schema) on a new episode / obs.
    """
    agent = _StubAgent()
    obs_forced = {
        "available_tools": [_submit_schema_dict()],
        "metadata": {"task": "tool_detection"},
    }
    agent.act(obs_forced)
    # Fresh obs with both tools (simulating a new episode reset)
    obs_full = {
        "available_tools": [_perceive_schema_dict(), _submit_schema_dict()],
        "metadata": {"task": "tool_detection"},
    }
    agent.act(obs_full)
    assert set(_actions_allowed_by(agent.captured_schemas[-1])) == {"perceive", "submit"}


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
