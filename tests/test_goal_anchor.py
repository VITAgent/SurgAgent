"""Unit tests for goal anchoring in ``BaseAgent._obs_to_text``.

The env only ships ``goal`` in the initial observation; ``_augment_obs`` drops
it from later steps. Anchoring re-injects a compact goal reminder on every turn
after step 0 so long multi-step trajectories stay on task. These tests cover:

1. Step-0 fast path still returns the verbatim goal (no anchor, no labels).
2. Later turns prepend a "Task reminder" block carrying the goal.
3. ``anchor_goal=False`` disables re-injection (clean ablation switch).
4. ``anchor_goal_max_chars`` truncates the re-injected goal.
5. Batch-loop path (stash wiped) recovers the goal from ``user_0`` history,
   including the multimodal (text + image blocks) shape.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import envs  # noqa: F401 - register envs
from surgagent.agents.base import BaseAgent
from surgagent.agents.structured_output.base import LLMResponse

GOAL = (
    "What is the current surgical phase? Reply with exactly one label: "
    "preparation, clipping, dissection, retraction."
)


class _StubAgent(BaseAgent):
    """Minimal concrete agent; no LLM calls are made in these tests."""

    def __init__(self, config=None):
        super().__init__(config=config or {})

    def _call_llm(self, messages, **extra):  # pragma: no cover - unused here
        return LLMResponse(content=""), {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def test_step0_returns_verbatim_goal_without_anchor():
    agent = _StubAgent()
    text = agent._obs_to_text({"goal": GOAL, "step": 0, "available_tools": [{"name": "submit"}]})
    assert text == GOAL
    assert "Task reminder" not in text


def test_later_turn_reinjects_goal_anchor():
    agent = _StubAgent()
    agent._obs_to_text({"goal": GOAL, "step": 0})  # capture
    text = agent._obs_to_text({"output": "perceive: grasper visible", "step": 1})
    assert text.startswith("Task reminder")
    assert GOAL in text
    assert "Last tool output" in text
    # The full "Goal:" instruction block is NOT repeated on later turns.
    assert "Goal:" not in text


def test_anchor_can_be_disabled():
    agent = _StubAgent(config={"anchor_goal": False})
    agent._obs_to_text({"goal": GOAL, "step": 0})
    text = agent._obs_to_text({"output": "x", "step": 1})
    assert "Task reminder" not in text
    assert GOAL not in text


def test_anchor_respects_max_chars():
    agent = _StubAgent(config={"anchor_goal_max_chars": 20})
    agent._obs_to_text({"goal": GOAL, "step": 0})
    text = agent._obs_to_text({"output": "x", "step": 1})
    assert "Task reminder" in text
    assert "…" in text
    assert GOAL not in text  # truncated


def test_reset_clears_anchor():
    agent = _StubAgent()
    agent._obs_to_text({"goal": GOAL, "step": 0})
    agent.reset()
    # No goal seen and no history → no anchor on a later turn.
    text = agent._obs_to_text({"output": "x", "step": 1})
    assert "Task reminder" not in text


def test_batch_loop_recovers_goal_from_history():
    """Stash wiped (per-step reset), goal recovered from restored user_0."""
    agent = _StubAgent()
    agent._conversation = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": GOAL},
        {"role": "assistant", "content": "..."},
    ]
    text = agent._obs_to_text({"output": "tool out", "step": 2})
    assert "Task reminder" in text
    assert GOAL in text


def test_batch_loop_recovers_goal_from_multimodal_history():
    agent = _StubAgent()
    agent._conversation = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": GOAL},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
            ],
        },
    ]
    text = agent._obs_to_text({"output": "tool out", "step": 1})
    assert "Task reminder" in text
    assert GOAL in text


# ----------------------------------------------------------------------------
# No-tool is plain CoT (no agent-style decomposition); decomposition is
# tool-only. These guard the assembled system prompts on both sides.
# ----------------------------------------------------------------------------

def test_no_tool_system_prompt_is_role_only_no_decomposition():
    """No-tool base is a plain CoT VQA — no agent-style task decomposition."""
    agent = _StubAgent(config={"no_tool": True})
    prompt = agent._build_system_prompt([])
    assert "{TASK_ANCHORING_PROMPT}" not in prompt      # no leftover placeholder
    assert "surgical visual question" in prompt         # role kept
    # Decomposition is tool-only; it must NOT appear in no-tool.
    assert "Identify the required answer format" not in prompt
    assert "evidence gap" not in prompt
    # reasoning defaults off → direct answer, no CoT instruction.
    assert "step by step" not in prompt


def test_no_tool_system_prompt_prompts_stepwise_cot_when_reasoning_on():
    """With reasoning on, no-tool gets a plain step-by-step CoT into reasoning."""
    agent = _StubAgent(config={"no_tool": True, "reasoning_mode": "on"})
    prompt = agent._build_system_prompt([])
    assert "step by step" in prompt
    assert 'in the "reasoning" field' in prompt
    assert '"reasoning": "<step-by-step reasoning>"' in prompt
    # Still no agent-style decomposition in no-tool.
    assert "Identify the required answer format" not in prompt


def test_tool_system_prompt_still_has_task_decomposition():
    """Decoupling no-tool must not strip decomposition from the tool agent."""
    agent = _StubAgent(config={})  # tool mode (TextJSONContract)
    prompt = agent._build_system_prompt([])
    assert "{TASK_ANCHORING_PROMPT}" not in prompt          # placeholder gone
    # Decomposition is now prose, not a numbered template.
    assert "what form the answer must take" in prompt
    assert "A hunch is not evidence" in prompt
