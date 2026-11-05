"""Tests for agent base class parsing and conversation management."""

import base64
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

import envs  # noqa: F401
import pytest
import surgagent
from surgagent.agents.base import BaseAgent, AgentResponse
from surgagent.agents.claude_agent import ClaudeAgent
from surgagent.agents.openai_agent import OpenAIAgent
from surgagent.agents.structured_output import (
    AnthropicDirectAnswerContract,
    AnthropicStructuredContract,
    OpenAIDirectAnswerContract,
    OpenAIStructuredContract,
    TextJSONContract,
    VLLMDirectAnswerContract,
    VLLMGuidedContract,
)
from surgagent.agents.vllm_agent import VLLMAgent
from surgagent.agents.structured_output.base import LLMResponse, ParsedText
from surgagent.agents.structured_output.text import DirectAnswerContract
from surgagent.core.schema import ActionCall, ActionParseError, AgentStep, ParameterSchema, ToolSchema


class EchoAgent(BaseAgent):
    """Test double that returns a pre-configured raw response."""

    def __init__(self, raw_response: str):
        super().__init__(config={"n_retries": 2, "reasoning_mode": "on"})
        self._raw = raw_response

    def _call_llm(self, messages, **_):
        return LLMResponse(content=self._raw), {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


class StubOpenAIAgent(OpenAIAgent):
    """OpenAI agent test double that avoids importing the real SDK."""

    def __init__(self, config=None):
        self.seen_messages = None
        # Accept test-specific overrides so one stub can cover both the
        # default vision-on path and explicit ``vision=False`` regressions.
        merged_config = {"model": "gpt-4o", "n_retries": 1}
        if config:
            merged_config.update(config)
        super().__init__(config=merged_config)

    def _build_client(self):
        return object()

    def _call_llm(self, messages, **_):
        self.seen_messages = messages
        return LLMResponse(content='{"action": "submit", "params": {"answer": "ok"}}'), {}


class StubVLLMAgent(VLLMAgent):
    """vLLM agent test double that avoids importing the real SDK."""

    def __init__(self, config=None, contract=None):
        self.seen_messages = None
        # Keep the stub multimodal-capable by default so tests exercise the
        # same code path we expect to use for local vision-language models.
        merged_config = {"model": "Qwen/Qwen2.5-VL-3B-Instruct", "n_retries": 1}
        if config:
            merged_config.update(config)
        super().__init__(config=merged_config, contract=contract)

    def _build_client(self):
        return object()

    def _call_llm(self, messages, **_):
        self.seen_messages = messages
        return LLMResponse(content='{"action": "submit", "params": {"answer": "ok"}}'), {}


class StubClaudeAgent(ClaudeAgent):
    """Claude agent test double that avoids importing the real SDK."""

    def __init__(self, config=None, contract=None):
        self.seen_messages = None
        self.seen_kwargs = None
        merged_config = {"model": "claude-haiku-4-5-20251001", "n_retries": 1}
        if config:
            merged_config.update(config)
        super().__init__(config=merged_config, contract=contract)

    def _build_client(self):
        return object()

    def _call_llm(self, messages, **extra_kwargs):
        self.seen_messages = messages
        self.seen_kwargs = extra_kwargs
        return LLMResponse(
            content='{"action_call": {"action": "submit", "params": {"answer": "ok"}}}',
            tool_calls=[
                {
                    "name": "emit_agent_step",
                    "input": {"action_call": {"action": "submit", "params": {"answer": "ok"}}},
                }
            ],
        ), {}


class TestActionParsing:
    """Parsing is now owned by ActionCall.parse — tests live here too."""

    def test_valid_json_action_with_reasoning_key(self):
        raw = '{"reasoning": "Need evidence first.", "action": "lookup", "params": {"keyword": "trocar"}}'
        r = ActionCall.parse(raw)
        assert isinstance(r, ActionCall)
        assert r.action == "lookup"
        assert r.params == {"keyword": "trocar"}

    def test_valid_json_action(self):
        raw = '{"action": "lookup", "params": {"keyword": "trocar"}}'
        r = ActionCall.parse(raw)
        assert isinstance(r, ActionCall)
        assert r.action == "lookup"
        assert r.params == {"keyword": "trocar"}

    def test_action_in_code_fence(self):
        raw = '```json\n{"action": "submit", "params": {"answer": "CO2"}}\n```'
        r = ActionCall.parse(raw)
        assert isinstance(r, ActionCall)
        assert r.action == "submit"
        assert r.params["answer"] == "CO2"

    def test_missing_action_key(self):
        raw = '{"tool": "lookup", "params": {}}'
        r = ActionCall.parse(raw)
        assert isinstance(r, ActionParseError)
        assert "'action' key missing" in r.reason

    def test_no_json(self):
        r = ActionCall.parse("I don't know.")
        assert isinstance(r, ActionParseError)

    def test_invalid_json(self):
        r = ActionCall.parse('{"action": "lookup", "params":')
        assert isinstance(r, ActionParseError)

    def test_params_not_dict(self):
        r = ActionCall.parse('{"action": "lookup", "params": "bad"}')
        assert isinstance(r, ActionParseError)

    def test_direct_answer_contract_returns_parsed_text(self):
        contract = DirectAnswerContract()
        r = contract.parse(LLMResponse(content='{"answer": "CO2"}'))
        assert isinstance(r, ParsedText)
        assert r.text == "CO2"
        assert r.raw == '{"answer": "CO2"}'

    def test_direct_answer_contract_returns_reasoning_when_enabled(self):
        contract = DirectAnswerContract()
        contract.set_reasoning_mode("on")
        r = contract.parse(
            LLMResponse(
                content=(
                    '{"reasoning": "CO2 is the standard insufflation gas.", '
                    '"answer": "CO2"}'
                )
            )
        )
        assert isinstance(r, ParsedText)
        assert r.text == "CO2"
        assert r.reasoning == "CO2 is the standard insufflation gas."

    def test_direct_answer_contract_accepts_top_level_triplet_list(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "triplet_detection"}})
        r = contract.parse(
            LLMResponse(
                content='["<grasper, retract, gallbladder>", "<grasper, retract, gallbladder>"]'
            )
        )
        assert isinstance(r, ParsedText)
        assert r.text == '["<grasper, retract, gallbladder>"]'

    def test_direct_answer_contract_treats_empty_object_as_empty_list_for_triplets(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "triplet_detection"}})
        r = contract.parse(LLMResponse(content="{}"))
        assert isinstance(r, ParsedText)
        assert r.text == "[]"

    def test_direct_answer_contract_accepts_reasoning_json_code_fence(self):
        contract = DirectAnswerContract()
        contract.set_reasoning_mode("on")
        r = contract.parse(
            LLMResponse(
                content=(
                    "```json\n"
                    '{"reasoning": "CO2 is the standard insufflation gas.", "answer": "CO2"}\n'
                    "```"
                )
            )
        )
        assert isinstance(r, ParsedText)
        assert r.text == "CO2"
        assert r.reasoning == "CO2 is the standard insufflation gas."

    def test_direct_answer_contract_uses_box_list_schema_for_tool_localization(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "tool_localization"}})
        prompt = contract.system_prompt_suffix([])
        assert '"answer": [{"instrument": "<instrument>"' in prompt
        assert 'return an empty list for "answer"' in prompt
        assert "Do not copy the numeric example values" in prompt

    def test_direct_answer_contract_uses_label_list_schema_for_tool_detection(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "tool_detection"}})
        prompt = contract.system_prompt_suffix([])
        assert '{"answer": ["<label1>", "<label2>"]}' in prompt
        assert 'return an empty list for "answer"' in prompt

    def test_direct_answer_contract_uses_object_schema_for_cvs_assessment(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "cvs_assessment"}})
        prompt = contract.system_prompt_suffix([])
        assert '{"answer": {"c1": 0, "c2": 1, "c3": 2}}' in prompt
        assert "Do not copy the numeric example values" in prompt

    def test_direct_answer_suffix_prompts_stepwise_cot_when_on(self):
        """reasoning on: plain step-by-step CoT routed to the ``reasoning`` field."""
        contract = DirectAnswerContract()
        contract.set_reasoning_mode("on")
        prompt = contract.system_prompt_suffix([])
        assert "step by step" in prompt
        assert 'in the "reasoning" field' in prompt
        assert '"reasoning": "<step-by-step reasoning>"' in prompt
        # No agent-style decomposition language should leak into no-tool.
        assert "task decomposition" not in prompt
        assert "evidence gap" not in prompt

    def test_direct_answer_suffix_answers_directly_when_off(self):
        """reasoning off: answer directly — bare {answer} object, no CoT."""
        contract = DirectAnswerContract()  # reasoning defaults to off
        prompt = contract.system_prompt_suffix([])
        assert '"reasoning"' not in prompt          # no reasoning key
        assert "step by step" not in prompt         # no CoT instruction
        assert '{"answer": "<direct answer>"}' in prompt

    def test_direct_answer_contract_parses_tool_localization_answer_list(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "tool_localization"}})
        r = contract.parse(
            LLMResponse(
                content=(
                    '{"answer": [{"instrument": "grasper", "x1": 0.51, "y1": 0.18, '
                    '"w": 0.22, "h": 0.12}]}'
                )
            )
        )
        assert isinstance(r, ParsedText)
        assert r.text == '[{"instrument": "grasper", "x1": 0.51, "y1": 0.18, "w": 0.22, "h": 0.12}]'

    def test_direct_answer_contract_parses_tool_localization_answer_list_with_reasoning(self):
        contract = DirectAnswerContract()
        contract.set_reasoning_mode("on")
        contract.set_runtime_context({"metadata": {"task": "tool_localization"}})
        r = contract.parse(
            LLMResponse(
                content=(
                    '{"reasoning": "One clear grasper is visible.", '
                    '"answer": [{"instrument": "grasper", "x1": 0.51, "y1": 0.18, "w": 0.22, "h": 0.12}]}'
                )
            )
        )
        assert isinstance(r, ParsedText)
        assert r.reasoning == "One clear grasper is visible."
        assert r.text == '[{"instrument": "grasper", "x1": 0.51, "y1": 0.18, "w": 0.22, "h": 0.12}]'

    def test_direct_answer_contract_parses_tool_detection_answer_list(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "tool_detection"}})
        r = contract.parse(LLMResponse(content='{"answer": ["grasper", "hook"]}'))
        assert isinstance(r, ParsedText)
        assert r.text == '["grasper", "hook"]'

    def test_direct_answer_contract_parses_triplet_detection_answer_list(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "triplet_detection"}})
        r = contract.parse(
            LLMResponse(
                content=(
                    '{"answer": [{"instrument": "grasper", "verb": "grasp", '
                    '"target": "gallbladder"}]}'
                )
            )
        )
        assert isinstance(r, ParsedText)
        assert r.text == '["<grasper, grasp, gallbladder>"]'

    def test_direct_answer_contract_filters_invalid_triplets_and_deduplicates(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "triplet_detection"}})
        r = contract.parse(
            LLMResponse(
                content=(
                    '{"answer": ["<grasper, grasp, gallbladder>", "bad", '
                    '"<grasper,grasp,gallbladder>", {"instrument": "hook", "verb": "dissect", '
                    '"target": "gallbladder"}]}'
                )
            )
        )
        assert isinstance(r, ParsedText)
        assert r.text == '["<grasper, grasp, gallbladder>", "<hook, dissect, gallbladder>"]'

    def test_direct_answer_contract_limits_triplet_list_length(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "triplet_detection"}})
        r = contract.parse(
            LLMResponse(
                content=(
                    '{"answer": ['
                    '"<grasper, grasp, gallbladder>", '
                    '"<hook, dissect, cystic_plate>", '
                    '"<bipolar, coagulate, blood_vessel>", '
                    '"<clipper, clip, cystic_duct>", '
                    '"<scissors, cut, cystic_artery>", '
                    '"<irrigator, irrigate, fluid>"'
                    ']}'
                )
            )
        )
        assert isinstance(r, ParsedText)
        assert r.text == (
            '["<grasper, grasp, gallbladder>", "<hook, dissect, cystic_plate>", '
            '"<bipolar, coagulate, blood_vessel>", "<clipper, clip, cystic_duct>", '
            '"<scissors, cut, cystic_artery>"]'
        )

    def test_direct_answer_contract_accepts_top_level_triplet_list(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "triplet_detection"}})
        r = contract.parse(LLMResponse(content='["<grasper, retract, gallbladder>"]'))
        assert isinstance(r, ParsedText)
        assert r.text == '["<grasper, retract, gallbladder>"]'

    def test_direct_answer_contract_parses_cvs_assessment_answer_object(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "cvs_assessment"}})
        r = contract.parse(LLMResponse(content='{"answer": {"c1": 2, "c2": 1, "c3": 0}}'))
        assert isinstance(r, ParsedText)
        assert r.text == '{"c1": 2, "c2": 1, "c3": 0}'

    def test_direct_answer_contract_requires_reasoning_key_when_enabled(self):
        contract = DirectAnswerContract()
        contract.set_reasoning_mode("on")
        r = contract.parse(LLMResponse(content='{"answer": "CO2"}'))
        assert isinstance(r, ActionParseError)
        assert "missing required top-level key" in r.reason

    def test_direct_answer_contract_rejects_wrong_label_list_shape(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "tool_detection"}})
        r = contract.parse(LLMResponse(content='{"answer": "grasper"}'))
        assert isinstance(r, ActionParseError)
        assert "list of strings" in r.reason

    def test_direct_answer_contract_rejects_triplet_with_missing_key(self):
        contract = DirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "triplet_detection"}})
        r = contract.parse(
            LLMResponse(content='{"answer": [{"instrument": "grasper", "verb": "grasp"}]}')
        )
        assert isinstance(r, ActionParseError)
        assert "instrument, verb, target" in r.reason

    def test_direct_answer_contract_rejects_extra_top_level_key_when_reasoning_is_off(self):
        contract = DirectAnswerContract()
        r = contract.parse(LLMResponse(content='{"answer": "CO2", "reasoning": "extra"}'))
        assert isinstance(r, ActionParseError)
        assert "unexpected top-level key" in r.reason


class TestAgentAct:
    def test_successful_act(self):
        agent = EchoAgent(
            'Reasoning: Need evidence first.\n{"action": "lookup", "params": {"keyword": "trocar"}}'
        )
        obs = {"goal": "test", "available_tools": [], "step": 0}
        response = agent.act(obs)
        assert response.action == "lookup"
        assert response.reasoning == "Need evidence first."
        assert response.action_call is not None
        assert response.raw_request
        assert not response.is_error

    def test_reset_clears_history(self):
        agent = EchoAgent('{"action": "lookup", "params": {}}')
        obs = {"goal": "test", "available_tools": [], "step": 0}
        agent.act(obs)
        assert len(agent._conversation) > 0
        agent.reset()
        assert len(agent._conversation) == 0

    def test_usage_accumulates(self):
        agent = EchoAgent('{"action": "lookup", "params": {}}')
        obs = {"goal": "test", "available_tools": [], "step": 0}
        agent.act(obs)
        assert agent.total_usage["total_tokens"] == 15

    def test_usage_accumulates_provider_specific_cache_metrics(self):
        class CacheUsageAgent(BaseAgent):
            def _call_llm(self, messages, **_):
                return LLMResponse(content='{"action": "lookup", "params": {}}'), {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "cached_prompt_tokens": 8,
                }

        agent = CacheUsageAgent(config={"n_retries": 1})
        obs = {"goal": "test", "available_tools": [], "step": 0}
        agent.act(obs)
        assert agent.total_usage["cached_prompt_tokens"] == 8

    def test_reset_clears_usage_and_cost(self):
        agent = EchoAgent('{"action": "lookup", "params": {}}')
        agent.config["model"] = "gpt-4o-mini"
        obs = {"goal": "test", "available_tools": [], "step": 0}
        agent.act(obs)
        assert agent.total_usage["total_tokens"] == 15
        assert agent.total_cost["total_cost_usd"] > 0
        agent.reset()
        assert agent.total_usage["total_tokens"] == 0
        assert agent.total_cost["total_cost_usd"] == 0.0

    def test_cost_accumulates_cache_aware_metrics(self):
        class CacheCostAgent(BaseAgent):
            def _call_llm(self, messages, **_):
                return LLMResponse(content='{"action": "lookup", "params": {}}'), {
                    "prompt_tokens": 1000,
                    "completion_tokens": 100,
                    "total_tokens": 1100,
                    "cached_prompt_tokens": 600,
                }

        agent = CacheCostAgent(config={"model": "gpt-4o", "n_retries": 1})
        obs = {"goal": "test", "available_tools": [], "step": 0}
        agent.act(obs)

        assert agent.total_cost["total_cost_usd"] > 0.0
        assert agent.total_cost["total_cost_without_cache_usd"] > agent.total_cost["total_cost_usd"]
        assert agent.total_cost["cache_savings_usd"] > 0.0

    def test_retry_on_parse_error(self):
        call_count = 0

        class RetryAgent(BaseAgent):
            def _call_llm(self_inner, messages, **_):
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    return LLMResponse(content="not json"), {}
                return LLMResponse(content='{"action": "submit", "params": {"answer": "yes"}}'), {}

        agent = RetryAgent(config={"n_retries": 3})
        obs = {"goal": "test", "available_tools": [], "step": 0}
        response = agent.act(obs)
        assert response.action == "submit"
        assert call_count == 2

    def test_direct_answer_contract_returns_text_response(self):
        class DirectAnswerAgent(BaseAgent):
            seen_messages = None

            def __init__(self):
                super().__init__(config={"n_retries": 1, "no_tool": True})

            def _call_llm(self, messages, **_):
                self.seen_messages = messages
                return LLMResponse(content='{"answer": "CO2"}'), {}

        agent = DirectAnswerAgent()
        obs = {"goal": "What gas is used for pneumoperitoneum?", "available_tools": [], "step": 0}
        response = agent.act(obs)
        assert response.action is None
        assert response.env_action == "CO2"
        assert response.parsed_text == "CO2"
        assert response.action_call is None
        assert response.is_text_response is True
        assert response.params == {}
        assert not response.is_error
        assert agent.seen_messages is not None
        assert '{"answer": "<direct answer>"}' in agent.seen_messages[0]["content"]
        assert "You have access to a set of tools." not in agent.seen_messages[0]["content"]

    def test_no_tool_reasoning_mode_on_returns_reasoning(self):
        class DirectAnswerAgent(BaseAgent):
            def __init__(self):
                super().__init__(config={"n_retries": 1, "no_tool": True, "reasoning_mode": "on"})

            def _call_llm(self, messages, **_):
                return LLMResponse(
                    content='{"reasoning": "CO2 is the standard insufflation gas.", "answer": "CO2"}'
                ), {}

        agent = DirectAnswerAgent()
        obs = {"goal": "What gas is used for pneumoperitoneum?", "available_tools": [], "step": 0}
        response = agent.act(obs)

        assert response.parsed_text == "CO2"
        assert response.reasoning == "CO2 is the standard insufflation gas."
        assert response.env_action == "CO2"

    def test_no_tool_tool_localization_returns_json_box_list(self):
        class DirectAnswerAgent(BaseAgent):
            def __init__(self):
                super().__init__(config={"n_retries": 1, "no_tool": True})

            def _call_llm(self, messages, **_):
                return LLMResponse(
                    content='{"answer": [{"instrument": "grasper", "x1": 0.51, "y1": 0.18, "w": 0.22, "h": 0.12}]}'
                ), {}

        agent = DirectAnswerAgent()
        obs = {
            "goal": "Locate all surgical instruments in this frame.",
            "available_tools": [],
            "step": 0,
            "metadata": {"task": "tool_localization"},
        }
        response = agent.act(obs)

        assert response.parsed_text == '[{"instrument": "grasper", "x1": 0.51, "y1": 0.18, "w": 0.22, "h": 0.12}]'
        assert response.env_action == '[{"instrument": "grasper", "x1": 0.51, "y1": 0.18, "w": 0.22, "h": 0.12}]'

    def test_no_tool_triplet_detection_returns_json_triplet_list(self):
        class DirectAnswerAgent(BaseAgent):
            def __init__(self):
                super().__init__(config={"n_retries": 1, "no_tool": True})

            def _call_llm(self, messages, **_):
                return LLMResponse(
                    content=(
                        '{"answer": [{"instrument": "grasper", "verb": "grasp", '
                        '"target": "gallbladder"}]}'
                    )
                ), {}

        agent = DirectAnswerAgent()
        obs = {
            "goal": "Identify all surgical action triplets in this frame.",
            "available_tools": [],
            "step": 0,
            "metadata": {"task": "triplet_detection"},
        }
        response = agent.act(obs)

        assert response.parsed_text == '["<grasper, grasp, gallbladder>"]'
        assert response.is_text_response is True
        assert response.is_error is False

    def test_invalid_reasoning_mode_raises(self):
        class BadModeAgent(BaseAgent):
            def _call_llm(self, messages, **_):
                return LLMResponse(content='{"action": "lookup", "params": {}}'), {}

        with pytest.raises(ValueError, match="Unsupported reasoning_mode"):
            BadModeAgent(config={"reasoning_mode": "maybe"})

    def test_direct_answer_contract_strips_code_fence(self):
        class DirectAnswerAgent(BaseAgent):
            def __init__(self):
                super().__init__(config={"n_retries": 1, "no_tool": True})

            def _call_llm(self, messages, **_):
                return LLMResponse(content='```json\n{"answer": "Gallbladder"}\n```'), {}

        agent = DirectAnswerAgent()
        obs = {"goal": "What organ is removed in cholecystectomy?", "available_tools": [], "step": 0}
        response = agent.act(obs)
        assert response.action is None
        assert response.env_action == "Gallbladder"
        assert response.action_call is None

    def test_direct_answer_contract_extracts_json_object_from_noisy_text(self):
        class DirectAnswerAgent(BaseAgent):
            def __init__(self):
                super().__init__(config={"n_retries": 1, "no_tool": True})

            def _call_llm(self, messages, **_):
                return LLMResponse(content='Answer: {"answer": "Gallbladder"}\nDone.'), {}

        agent = DirectAnswerAgent()
        obs = {"goal": "What organ is removed in cholecystectomy?", "available_tools": [], "step": 0}
        response = agent.act(obs)
        assert response.action is None
        assert response.env_action == "Gallbladder"
        assert response.action_call is None

    def test_no_tool_retry_prompt_requests_plain_answer(self):
        seen_messages = []

        class RetryDirectAnswerAgent(BaseAgent):
            def __init__(self):
                super().__init__(config={"n_retries": 2, "no_tool": True})
                self._attempt = 0

            def _call_llm(self, messages, **_):
                self._attempt += 1
                seen_messages.append(messages[-1]["content"])
                if self._attempt == 1:
                    return LLMResponse(content=""), {}
                return LLMResponse(content='{"answer": "CO2"}'), {}

        agent = RetryDirectAnswerAgent()
        obs = {"goal": "What gas is used for pneumoperitoneum?", "available_tools": [], "step": 0}
        response = agent.act(obs)

        assert response.env_action == "CO2"
        assert '{"answer": "<direct answer>"}' in seen_messages[-1]


class TestOpenAIMultimodalMessages:
    def test_default_max_frames_is_inferred_from_model_size(self):
        small_agent = StubOpenAIAgent(config={"model": "Qwen/Qwen3-VL-8B-Instruct"})
        large_agent = StubOpenAIAgent(config={"model": "Qwen/Qwen2.5-VL-32B-Instruct"})

        assert small_agent.config["max_frames"] == 8
        assert large_agent.config["max_frames"] == 16

    def test_media_is_uniformly_downsampled_before_prompt_assembly(self):
        agent = StubOpenAIAgent(config={"max_frames": 4})

        message = agent._obs_to_messages({
            "goal": "Assess the critical view of safety.",
            "step": 0,
            "media": [
                {"kind": "image", "role": f"frame-{idx}", "url": f"https://example.com/frame_{idx}.jpg"}
                for idx in range(7)
            ],
        })

        assert isinstance(message["content"], list)
        kept_urls = [
            block["image_url"]["url"]
            for block in message["content"][1:]
        ]
        assert kept_urls == [
            "https://example.com/frame_0.jpg",
            "https://example.com/frame_2.jpg",
            "https://example.com/frame_4.jpg",
            "https://example.com/frame_6.jpg",
        ]

    def test_media_downsampling_preserves_short_sequences(self):
        agent = StubOpenAIAgent(config={"max_frames": 4})

        message = agent._obs_to_messages({
            "goal": "Assess the current dissection plane.",
            "step": 0,
            "media": [
                {"kind": "image", "role": f"frame-{idx}", "url": f"https://example.com/frame_{idx}.jpg"}
                for idx in range(4)
            ],
        })

        kept_urls = [block["image_url"]["url"] for block in message["content"][1:]]
        assert kept_urls == [
            "https://example.com/frame_0.jpg",
            "https://example.com/frame_1.jpg",
            "https://example.com/frame_2.jpg",
            "https://example.com/frame_3.jpg",
        ]

    def test_max_frames_must_be_at_least_two_when_configured(self):
        with pytest.raises(ValueError, match="max_frames"):
            StubOpenAIAgent(config={"max_frames": 1})

    def test_video_frames_become_image_blocks_by_default(self):
        encoded_frame = base64.b64encode(b"video-frame-bytes").decode("ascii")
        agent = StubOpenAIAgent()

        message = agent._obs_to_messages({
            "goal": "Inspect the current surgical frame.",
            "step": 0,
            "video_frames": [encoded_frame],
        })

        assert message["role"] == "user"
        assert isinstance(message["content"], list)
        assert message["content"][0]["type"] == "text"
        assert message["content"][1]["type"] == "image_url"
        assert message["content"][1]["image_url"]["url"] == (
            f"data:image/jpeg;base64,{encoded_frame}"
        )

    def test_video_frames_are_ignored_when_vision_is_disabled(self):
        encoded_frame = base64.b64encode(b"video-frame-bytes").decode("ascii")
        agent = StubOpenAIAgent(config={"vision": False})

        message = agent._obs_to_messages({
            "goal": "Inspect the current surgical frame.",
            "step": 0,
            "video_frames": [encoded_frame],
        })

        assert message == {
            "role": "user",
            "content": "Inspect the current surgical frame.",
        }

    def test_media_image_path_becomes_image_block(self, tmp_path):
        frame_bytes = b"fake-jpeg-bytes"
        frame_path = tmp_path / "frame_000000.jpg"
        frame_path.write_bytes(frame_bytes)

        agent = StubOpenAIAgent()
        message = agent._obs_to_messages({
            "goal": "Identify the tools in this frame.",
            "step": 0,
            "media": [{"kind": "image", "role": "primary", "path": str(frame_path)}],
        })

        assert message["role"] == "user"
        assert isinstance(message["content"], list)
        assert message["content"][0]["type"] == "text"
        assert message["content"][1]["type"] == "image_url"

        data_url = message["content"][1]["image_url"]["url"]
        prefix = "data:image/jpeg;base64,"
        assert data_url.startswith(prefix)
        assert base64.b64decode(data_url.removeprefix(prefix)) == frame_bytes

    def test_inline_media_data_becomes_multimodal_payload_in_act(self):
        encoded_frame = base64.b64encode(b"frame-bytes").decode("ascii")
        agent = StubOpenAIAgent()

        response = agent.act({
            "goal": "Identify the surgical phase in this frame.",
            "available_tools": [],
            "step": 0,
            "media": [{"kind": "image", "role": "primary", "data": encoded_frame}],
        })

        assert response.action == "submit"
        assert agent.seen_messages is not None

        user_message = agent.seen_messages[1]
        assert isinstance(user_message["content"], list)
        assert user_message["content"][1]["image_url"]["url"] == (
            f"data:image/jpeg;base64,{encoded_frame}"
        )

    def test_missing_media_path_falls_back_to_text(self, tmp_path):
        agent = StubOpenAIAgent()
        message = agent._obs_to_messages({
            "goal": "Identify the tools in this frame.",
            "step": 0,
            "media": [{"kind": "image", "role": "primary", "path": str(tmp_path / "missing.jpg")}],
        })

        assert message == {
            "role": "user",
            "content": "Identify the tools in this frame.",
        }

    def test_multi_turn_does_not_resend_original_frame_or_repeat_goal(self, tmp_path):
        """Step 2's user turn should only carry the new overlay + tool output,
        not duplicate the original frame or repeat the goal string — those
        already live in user_0 from step 1."""
        original_bytes = b"fake-original-png-bytes"
        overlay_bytes = b"fake-overlay-jpg-bytes"
        original_path = tmp_path / "frame_000000.png"
        overlay_path = tmp_path / "step_0_fine.jpg"
        original_path.write_bytes(original_bytes)
        overlay_path.write_bytes(overlay_bytes)
        original_media = {"kind": "image", "role": "primary", "path": str(original_path)}
        overlay_media = {
            "kind": "image",
            "role": "perceive_overlay",
            "path": str(overlay_path),
            "artifact_id": "perceive-task-step0",
            "step": 0,
        }

        agent = StubOpenAIAgent()

        goal = "Identify the surgical tool and provide its bounding box."
        agent.act({
            "goal": goal,
            "available_tools": [],
            "step": 0,
            "media": [original_media],
        })

        # Step-1 obs mirrors ``SurgAgentGymEnv._augment_obs``: task goal and
        # original frame are re-injected, overlay is appended, ``step`` is 1.
        agent.act({
            "goal": goal,
            "output": "{'proposals': [...], 'annotated_image': '.../step_0_fine.jpg'}",
            "available_tools": [],
            "step": 1,
            "media": [original_media, overlay_media],
        })

        # After two act() calls the conversation should hold: system, user_0,
        # assistant_0, user_1, assistant_1. ``seen_messages`` captures the
        # payload sent on the last call (i.e. includes user_0 + user_1).
        assert agent.seen_messages is not None
        roles = [m["role"] for m in agent.seen_messages]
        assert roles == ["system", "user", "assistant", "user"]

        user_0, user_1 = agent.seen_messages[1], agent.seen_messages[3]

        # user_0 unchanged — text-only goal, exactly one original-frame image.
        assert isinstance(user_0["content"], list)
        user_0_images = [p for p in user_0["content"] if p.get("type") == "image_url"]
        assert len(user_0_images) == 1
        original_url = user_0_images[0]["image_url"]["url"]

        # user_1 must NOT restate the goal and must NOT retransmit the
        # original frame. Only the perceive overlay is new this turn.
        assert isinstance(user_1["content"], list)
        user_1_text = next(p["text"] for p in user_1["content"] if p.get("type") == "text")
        assert "Last tool output:" in user_1_text
        assert not user_1_text.startswith("Goal:")
        assert f"Goal: {goal}" not in user_1_text

        user_1_images = [p for p in user_1["content"] if p.get("type") == "image_url"]
        assert len(user_1_images) == 1, (
            "step-1 user turn should carry only the new overlay; the original "
            "frame is already in user_0 and must not be retransmitted."
        )
        overlay_url = user_1_images[0]["image_url"]["url"]
        assert overlay_url != original_url

    def test_three_turn_each_tool_turn_sends_only_new_overlay(self, tmp_path):
        """Canonical multi-turn shape: turn 1 = question + original frame,
        turn 2 = tool-1 result + overlay-1, turn 3 = tool-2 result + overlay-2.
        Each turn must carry ONLY its own new image."""
        original_path = tmp_path / "frame_000000.png"
        overlay_0_path = tmp_path / "step_0_fine.jpg"
        overlay_1_path = tmp_path / "step_1_fine.jpg"
        original_path.write_bytes(b"fake-original-png")
        overlay_0_path.write_bytes(b"fake-overlay-0-jpg")
        overlay_1_path.write_bytes(b"fake-overlay-1-jpg")

        original_media = {"kind": "image", "role": "primary", "path": str(original_path)}
        overlay_0 = {
            "kind": "image", "role": "perceive_overlay",
            "path": str(overlay_0_path), "artifact_id": "p-step0", "step": 0,
        }
        overlay_1 = {
            "kind": "image", "role": "perceive_overlay",
            "path": str(overlay_1_path), "artifact_id": "p-step1", "step": 1,
        }

        agent = StubOpenAIAgent()
        goal = "Identify the surgical tool and provide its bounding box."

        # Turn 1: question + original frame only.
        agent.act({"goal": goal, "available_tools": [], "step": 0, "media": [original_media]})
        # Turn 2: first perceive result + overlay-1 (env accumulates media).
        agent.act({
            "goal": goal, "output": "first perceive result",
            "available_tools": [], "step": 1,
            "media": [original_media, overlay_0],
        })
        # Turn 3: second perceive result + overlay-2.
        agent.act({
            "goal": goal, "output": "second perceive result",
            "available_tools": [], "step": 2,
            "media": [original_media, overlay_0, overlay_1],
        })

        roles = [m["role"] for m in agent.seen_messages]
        assert roles == ["system", "user", "assistant", "user", "assistant", "user"]

        user_1, user_2, user_3 = agent.seen_messages[1], agent.seen_messages[3], agent.seen_messages[5]

        def images_of(msg):
            return [p for p in msg["content"] if p.get("type") == "image_url"]

        # Exactly one image per tool-result turn, and they are all different.
        assert len(images_of(user_1)) == 1
        assert len(images_of(user_2)) == 1
        assert len(images_of(user_3)) == 1
        urls = {images_of(m)[0]["image_url"]["url"] for m in (user_1, user_2, user_3)}
        assert len(urls) == 3, "each turn must carry a distinct image"

        # Only turn 1 states the goal.
        u1_text = next(p["text"] for p in user_1["content"] if p.get("type") == "text")
        u2_text = next(p["text"] for p in user_2["content"] if p.get("type") == "text")
        u3_text = next(p["text"] for p in user_3["content"] if p.get("type") == "text")
        assert goal in u1_text
        assert f"Goal: {goal}" not in u2_text
        assert f"Goal: {goal}" not in u3_text
        assert "Last tool output:" in u2_text
        assert "second perceive result" in u3_text

    def test_reset_allows_original_frame_on_next_episode(self, tmp_path):
        """Dedup state must not leak across episodes: a fresh episode after
        ``reset()`` has to send the original frame again."""
        frame_bytes = b"fake-original-png-bytes"
        frame_path = tmp_path / "frame_000000.png"
        frame_path.write_bytes(frame_bytes)
        media = [{"kind": "image", "role": "primary", "path": str(frame_path)}]

        agent = StubOpenAIAgent()
        agent.act({"goal": "a", "available_tools": [], "step": 0, "media": media})
        agent.reset()
        agent.act({"goal": "b", "available_tools": [], "step": 0, "media": media})

        assert agent.seen_messages is not None
        user_msg = agent.seen_messages[1]
        images = [p for p in user_msg["content"] if p.get("type") == "image_url"]
        assert len(images) == 1, "reset() should clear the sent-image cache"


class TestOpenAISmokeBaseline:
    @pytest.fixture
    def tool_schemas(self):
        env = surgagent.make("SurgAgentGym/SurgAgentGymEnv-v0")
        try:
            return env.tool_schemas
        finally:
            env.close()

    def test_text_json_contract_is_default(self):
        # The smoke baseline should keep using prompt-based JSON output by
        # default. This is the broadest-compatible path across backends.
        agent = EchoAgent('{"action": "lookup", "params": {"keyword": "trocar"}}')
        assert isinstance(agent._contract, TextJSONContract)

    def test_openai_defaults_to_structured_contract(self):
        agent = StubOpenAIAgent(config={"model": "gpt-4o"})
        assert isinstance(agent._contract, OpenAIStructuredContract)

    def test_openai_uses_structured_direct_answer_contract_in_no_tool_mode(self):
        agent = StubOpenAIAgent(config={"model": "gpt-4o", "no_tool": True})
        assert isinstance(agent._contract, OpenAIDirectAnswerContract)

    def test_base_default_system_prompt_research_agent_framing(self, tool_schemas):
        class StubOpenAIAgent(OpenAIAgent):
            def _build_client(self):
                return object()

            def _call_llm(self, messages, **extra_kwargs):
                return LLMResponse(content='{"action": "submit", "params": {"answer": "CO2"}}'), {}

        agent = StubOpenAIAgent(config={"model": "gpt-4o"})
        prompt = agent._build_system_prompt(tool_schemas)

        # The shared baseline prompt now frames the agent as a research-style
        # reasoner without specialised surgical knowledge (rather than a
        # "surgical question-answering agent"), to counter 8B-VLM
        # over-confidence on visual reads. Structured-contract suffix still
        # contributes tool descriptions without the text-JSON instruction.
        assert "research-style reasoning agent" in prompt
        assert "do NOT have specialized surgical or anatomical knowledge" in prompt
        assert "what form the answer must take" in prompt
        assert "which look-alikes you have to rule out" in prompt
        assert "any evidence you need is still missing" in prompt
        assert "A hunch is not evidence" in prompt
        assert "Do not invent tool names, parameters, observations, or evidence" in prompt
        assert "Available tools:" in prompt
        assert "submit" in prompt
        assert "Reasoning: <brief rationale for the next action>" not in prompt
        assert '{"action": "<tool_name>", "params": {<key>: <value>, ...}}' not in prompt

    def test_openai_structured_contract_request_kwargs(self, tool_schemas):
        contract = OpenAIStructuredContract()
        contract.set_reasoning_mode("on")

        kwargs = contract.request_kwargs(tool_schemas)

        # OpenAI strict mode: top-level constrains reasoning + action_call,
        # action_call is an anyOf over per-tool branches (each with action
        # pinned via single-value enum and a strict-compliant params schema).
        assert kwargs["response_format"]["type"] == "json_schema"
        assert kwargs["response_format"]["json_schema"]["strict"] is True
        schema = kwargs["response_format"]["json_schema"]["schema"]
        assert kwargs["response_format"]["json_schema"]["name"] == "agent_step"
        assert schema["properties"]["reasoning"]["type"] == "string"
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == {"reasoning", "action_call"}
        action_schema = schema["properties"]["action_call"]
        branches = action_schema["anyOf"] if "anyOf" in action_schema else [action_schema]
        assert [b["properties"]["action"]["enum"][0] for b in branches] == [
            schema.name for schema in tool_schemas
        ]
        for branch in branches:
            assert branch["additionalProperties"] is False
            assert set(branch["required"]) == {"action", "params"}

    def test_text_contract_returns_step_level_reasoning(self):
        contract = TextJSONContract()
        contract.set_reasoning_mode("on")
        parsed = contract.parse(
            LLMResponse(
                content='Reasoning: Need evidence first.\n{"action": "lookup", "params": {"keyword": "trocar"}}'
            )
        )
        assert isinstance(parsed, AgentStep)
        assert parsed.reasoning == "Need evidence first."
        assert parsed.action_call is not None
        assert parsed.action_call.action == "lookup"

    def test_text_contract_omits_reasoning_when_disabled(self):
        contract = TextJSONContract()
        contract.set_reasoning_mode("off")
        parsed = contract.parse(
            LLMResponse(
                content='Reasoning: Need evidence first.\n{"action": "lookup", "params": {"keyword": "trocar"}}'
            )
        )
        assert isinstance(parsed, AgentStep)
        assert parsed.reasoning is None

    def test_openai_structured_contract_returns_step_level_reasoning(self):
        contract = OpenAIStructuredContract()
        contract.set_reasoning_mode("on")
        parsed = contract.parse(
            LLMResponse(
                content=(
                    '{"reasoning": "Need evidence first.", '
                    '"action_call": {"action": "lookup", "params": {"keyword": "trocar"}}}'
                )
            )
        )
        assert isinstance(parsed, AgentStep)
        assert parsed.reasoning == "Need evidence first."
        assert parsed.action_call is not None
        assert parsed.action_call.action == "lookup"
        assert parsed.action_call.params == {"keyword": "trocar"}

    def test_openai_structured_contract_omits_reasoning_schema_when_disabled(self, tool_schemas):
        contract = OpenAIStructuredContract()
        contract.set_reasoning_mode("off")
        schema = contract.request_kwargs(tool_schemas)["response_format"]["json_schema"]["schema"]
        assert "reasoning" not in schema["properties"]
        assert schema["required"] == ["action_call"]

    def test_openai_direct_answer_contract_request_kwargs_without_reasoning(self):
        contract = OpenAIDirectAnswerContract()
        schema = contract.request_kwargs([])["response_format"]["json_schema"]["schema"]

        assert schema["required"] == ["answer"]
        assert "reasoning" not in schema["properties"]
        assert schema["properties"]["answer"] == {"type": "string"}

    def test_openai_direct_answer_contract_request_kwargs_with_reasoning(self):
        contract = OpenAIDirectAnswerContract()
        contract.set_reasoning_mode("on")
        schema = contract.request_kwargs([])["response_format"]["json_schema"]["schema"]

        assert schema["required"] == ["reasoning", "answer"]
        assert schema["properties"]["reasoning"]["type"] == "string"
        assert schema["properties"]["answer"] == {"type": "string"}

    def test_openai_direct_answer_contract_uses_box_schema_for_tool_localization(self):
        contract = OpenAIDirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "tool_localization"}})
        schema = contract.request_kwargs([])["response_format"]["json_schema"]["schema"]

        answer_schema = schema["properties"]["answer"]
        assert answer_schema["type"] == "array"
        assert answer_schema["items"]["required"] == ["instrument", "x1", "y1", "w", "h"]

    def test_openai_direct_answer_contract_allows_empty_collection_for_triplet_detection(self):
        contract = OpenAIDirectAnswerContract()
        contract.set_runtime_context({"metadata": {"task": "triplet_detection"}})
        schema = contract.request_kwargs([])["response_format"]["json_schema"]["schema"]

        answer_schema = schema["properties"]["answer"]
        assert answer_schema == {
            "type": "array",
            "items": {"type": "string"},
        }

    def test_openai_structured_contract_prompt_omits_text_json_instruction(self, tool_schemas):
        contract = OpenAIStructuredContract()
        suffix = contract.system_prompt_suffix(tool_schemas)

        # Native structured output should still describe the tools, but it
        # should not duplicate the text-only JSON formatting instruction.
        assert "Available tools:" in suffix
        assert 'Respond ONLY with a JSON object' not in suffix

    def test_openai_call_llm_prefers_responses_api(self):
        class FakeResponses:
            def __init__(self):
                self.calls = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(
                    output_text='{"action": "lookup", "params": {"keyword": "trocar"}}',
                    output=[],
                    usage=SimpleNamespace(
                        input_tokens=11,
                        output_tokens=7,
                        total_tokens=18,
                    ),
                )

        class FakeClient:
            def __init__(self):
                self.responses = FakeResponses()
                self.chat = SimpleNamespace(completions=None)

        class StubOpenAIAgent(OpenAIAgent):
            def _build_client(self):
                return FakeClient()

        agent = StubOpenAIAgent(
            config={"model": "gpt-4o", "temperature": 0.0, "max_tokens": 128}
        )
        response, usage = agent._call_llm([{"role": "user", "content": "test"}])

        assert response.content == '{"action": "lookup", "params": {"keyword": "trocar"}}'
        assert usage == {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
        }
        request = agent._client.responses.calls[0]
        assert request["model"] == "gpt-4o"
        assert request["temperature"] == 0.0
        assert request["max_output_tokens"] == 128
        assert request["input"] == [
            {"role": "user", "content": [{"type": "input_text", "text": "test"}]}
        ]
        assert request["text"] == {"format": {"type": "text"}}

    def test_openai_call_llm_auto_falls_back_to_chat(self):
        class FakeCompletions:
            def __init__(self):
                self.calls = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"action": "lookup", "params": {"keyword": "trocar"}}',
                                tool_calls=None,
                            )
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_tokens=11,
                        completion_tokens=7,
                        total_tokens=18,
                    ),
                )

        class FakeClient:
            def __init__(self):
                self.responses = SimpleNamespace(create=self._raise_not_supported)
                self.chat = SimpleNamespace(completions=FakeCompletions())

            @staticmethod
            def _raise_not_supported(**_kwargs):
                raise RuntimeError("responses not supported")

        class StubOpenAIAgent(OpenAIAgent):
            def _build_client(self):
                return FakeClient()

        agent = StubOpenAIAgent(
            config={"model": "gpt-4o", "temperature": 0.0, "max_tokens": 128, "api_mode": "auto"}
        )
        response, usage = agent._call_llm([{"role": "user", "content": "test"}])

        assert response.content == '{"action": "lookup", "params": {"keyword": "trocar"}}'
        assert usage == {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
        }
        request = agent._client.chat.completions.calls[0]
        assert request["model"] == "gpt-4o"
        assert request["temperature"] == 0.0
        assert request["max_tokens"] == 128
        assert request["messages"] == [{"role": "user", "content": "test"}]

    def test_openai_call_llm_defaults_to_auto_fallback(self):
        class FakeCompletions:
            def __init__(self):
                self.calls = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"action": "lookup", "params": {"keyword": "trocar"}}',
                                tool_calls=None,
                            )
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_tokens=5,
                        completion_tokens=3,
                        total_tokens=8,
                    ),
                )

        class FakeClient:
            def __init__(self):
                self.responses = SimpleNamespace(create=self._raise_not_supported)
                self.chat = SimpleNamespace(completions=FakeCompletions())

            @staticmethod
            def _raise_not_supported(**_kwargs):
                raise RuntimeError("responses not supported")

        class StubOpenAIAgent(OpenAIAgent):
            def _build_client(self):
                return FakeClient()

        agent = StubOpenAIAgent(
            config={"model": "gpt-4o", "temperature": 0.0, "max_tokens": 128}
        )
        response, usage = agent._call_llm([{"role": "user", "content": "test"}])

        assert response.content == '{"action": "lookup", "params": {"keyword": "trocar"}}'
        assert usage == {
            "prompt_tokens": 5,
            "completion_tokens": 3,
            "total_tokens": 8,
        }
        request = agent._client.chat.completions.calls[0]
        assert request["messages"] == [{"role": "user", "content": "test"}]

    def test_openai_response_input_preserves_multimodal_blocks(self):
        agent = StubOpenAIAgent()
        content = agent._response_input_content(
            [
                {"type": "text", "text": "what is shown?"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}},
            ]
        )
        assert content == [
            {"type": "input_text", "text": "what is shown?"},
            {"type": "input_image", "image_url": "data:image/jpeg;base64,abc"},
        ]

    def test_openai_prompt_cache_options_are_forwarded_to_responses(self):
        class FakeResponses:
            def __init__(self):
                self.calls = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(
                    output_text='{"action": "lookup", "params": {"keyword": "trocar"}}',
                    output=[],
                    usage=SimpleNamespace(
                        input_tokens=11,
                        output_tokens=7,
                        total_tokens=18,
                        input_tokens_details=SimpleNamespace(cached_tokens=10),
                    ),
                )

        class FakeClient:
            def __init__(self):
                self.responses = FakeResponses()
                self.chat = SimpleNamespace(completions=None)

        class StubOpenAIAgent(OpenAIAgent):
            def _build_client(self):
                return FakeClient()

        agent = StubOpenAIAgent(
            config={
                "model": "gpt-4o",
                "prompt_caching": {"key": "surgbench", "retention": "24h"},
            }
        )
        _, usage = agent._call_llm([{"role": "user", "content": "test"}])

        request = agent._client.responses.calls[0]
        assert request["prompt_cache_key"] == "surgbench"
        assert request["prompt_cache_retention"] == "24h"
        assert usage["cached_prompt_tokens"] == 10

    def test_openai_prompt_cache_options_are_forwarded_to_chat(self):
        class FakeCompletions:
            def __init__(self):
                self.calls = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"action": "lookup", "params": {"keyword": "trocar"}}',
                                tool_calls=None,
                            )
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_tokens=11,
                        completion_tokens=7,
                        total_tokens=18,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=9),
                    ),
                )

        class FakeClient:
            def __init__(self):
                self.responses = SimpleNamespace(create=self._raise_not_supported)
                self.chat = SimpleNamespace(completions=FakeCompletions())

            @staticmethod
            def _raise_not_supported(**_kwargs):
                raise RuntimeError("responses not supported")

        class StubOpenAIAgent(OpenAIAgent):
            def _build_client(self):
                return FakeClient()

        agent = StubOpenAIAgent(
            config={
                "model": "gpt-4o",
                "api_mode": "chat",
                "prompt_caching": {"key": "episode-1", "retention": "in_memory"},
            }
        )
        _, usage = agent._call_llm([{"role": "user", "content": "test"}])

        request = agent._client.chat.completions.calls[0]
        assert request["prompt_cache_key"] == "episode-1"
        assert request["prompt_cache_retention"] == "in_memory"
        assert usage["cached_prompt_tokens"] == 9


class TestVLLMAgent:
    @pytest.fixture
    def tool_schemas(self):
        env = surgagent.make("SurgAgentGym/SurgAgentGymEnv-v0")
        try:
            return env.tool_schemas
        finally:
            env.close()

    def test_vllm_agent_defaults_to_guided_contract(self):
        agent = StubVLLMAgent()
        assert isinstance(agent._contract, VLLMGuidedContract)

    def test_vllm_agent_uses_guided_direct_answer_contract_in_no_tool_mode(self):
        agent = StubVLLMAgent(config={"no_tool": True})
        assert isinstance(agent._contract, VLLMDirectAnswerContract)

    def test_vllm_agent_uses_prompt_only_direct_answer_for_huatuo_in_no_tool_mode(self):
        agent = StubVLLMAgent(
            config={
                "model": "FreedomIntelligence/HuatuoGPT-Vision-34B-hf",
                "no_tool": True,
            }
        )
        assert isinstance(agent._contract, DirectAnswerContract)
        assert not isinstance(agent._contract, VLLMDirectAnswerContract)
        assert agent.config["n_retries"] == 2

    def test_vllm_agent_uses_prompt_only_direct_answer_for_pixtral_in_no_tool_mode(self):
        agent = StubVLLMAgent(
            config={
                "model": "mistralai/Pixtral-12B-2409",
                "no_tool": True,
            }
        )
        assert isinstance(agent._contract, DirectAnswerContract)
        assert not isinstance(agent._contract, VLLMDirectAnswerContract)
        assert agent.config["n_retries"] == 2

    def test_vllm_inherits_default_max_frames_policy(self):
        agent = StubVLLMAgent(config={"model": "OpenGVLab/InternVL2_5-8B"})
        assert agent.config["max_frames"] == 8

    def test_vllm_guided_contract_request_kwargs(self, tool_schemas):
        contract = VLLMGuidedContract(backend="xgrammar")
        contract.set_reasoning_mode("on")

        kwargs = contract.request_kwargs(tool_schemas)

        assert "extra_body" in kwargs
        assert kwargs["extra_body"]["guided_decoding_backend"] == "xgrammar"
        schema = kwargs["extra_body"]["guided_json"]
        assert schema["properties"]["reasoning"]["type"] == "string"
        action_schema = schema["properties"]["action_call"]
        branches = action_schema["anyOf"] if "anyOf" in action_schema else [action_schema]
        assert [branch["properties"]["action"]["const"] for branch in branches] == [schema.name for schema in tool_schemas]
        assert all(branch["required"] == ["action", "params"] for branch in branches)
        assert schema["required"] == ["reasoning", "action_call"]
        assert list(schema["properties"].keys()) == ["reasoning", "action_call"]
        assert schema["additionalProperties"] is False

    def test_vllm_guided_contract_returns_step_level_reasoning(self):
        contract = VLLMGuidedContract(backend="xgrammar")
        contract.set_reasoning_mode("on")
        parsed = contract.parse(
            LLMResponse(
                content=(
                    '{"reasoning": "Need evidence first.", '
                    '"action_call": {"action": "lookup", "params": {"keyword": "trocar"}}}'
                )
            )
        )
        assert isinstance(parsed, AgentStep)
        assert parsed.reasoning == "Need evidence first."
        assert parsed.action_call is not None
        assert parsed.action_call.action == "lookup"
        assert parsed.action_call.params == {"keyword": "trocar"}

    def test_vllm_guided_contract_recovers_malformed_wrapper_action_call(self):
        contract = VLLMGuidedContract(backend="xgrammar")
        parsed = contract.parse(
            LLMResponse(
                content=(
                    '{\n'
                    '  "action_call": {\n'
                    '    "action": "perceive",\n'
                    '    "params": {"frame": "current", "granularity": "coarse"}\n'
                    '  }\n'
                    '  "reasoning": "InternVL sometimes misses this comma."\n'
                    '}'
                )
            )
        )

        assert isinstance(parsed, AgentStep)
        assert parsed.action_call is not None
        assert parsed.action_call.action == "perceive"
        assert parsed.action_call.params == {
            "frame": "current",
            "granularity": "coarse",
        }

    def test_vllm_guided_contract_recovers_malformed_wrapper_reasoning(self):
        contract = VLLMGuidedContract(backend="xgrammar")
        contract.set_reasoning_mode("on")
        parsed = contract.parse(
            LLMResponse(
                content=(
                    '{"reasoning": "InternVL missed a comma." '
                    '"action_call": {"action": "submit", "params": {"answer": []}}}'
                )
            )
        )

        assert isinstance(parsed, AgentStep)
        assert parsed.reasoning == "InternVL missed a comma."
        assert parsed.action_call is not None
        assert parsed.action_call.action == "submit"

    def test_vllm_guided_contract_omits_reasoning_schema_when_disabled(self, tool_schemas):
        contract = VLLMGuidedContract(backend="xgrammar")
        contract.set_reasoning_mode("off")
        schema = contract.request_kwargs(tool_schemas)["extra_body"]["guided_json"]
        assert "reasoning" not in schema["properties"]
        assert schema["required"] == ["action_call"]

    def test_vllm_direct_answer_contract_request_kwargs_without_reasoning(self):
        contract = VLLMDirectAnswerContract(backend="xgrammar")
        schema = contract.request_kwargs([])["extra_body"]["guided_json"]

        assert schema["required"] == ["answer"]
        assert "reasoning" not in schema["properties"]
        assert schema["properties"]["answer"] == {"type": "string"}

    def test_vllm_direct_answer_contract_request_kwargs_with_reasoning(self):
        contract = VLLMDirectAnswerContract(backend="xgrammar")
        contract.set_reasoning_mode("on")
        schema = contract.request_kwargs([])["extra_body"]["guided_json"]

        assert schema["required"] == ["reasoning", "answer"]
        assert schema["properties"]["reasoning"]["type"] == "string"
        assert schema["properties"]["answer"] == {"type": "string"}

    def test_vllm_direct_answer_contract_uses_box_schema_for_tool_localization(self):
        contract = VLLMDirectAnswerContract(backend="xgrammar")
        contract.set_runtime_context({"metadata": {"task": "tool_localization"}})
        schema = contract.request_kwargs([])["extra_body"]["guided_json"]

        answer_schema = schema["properties"]["answer"]
        assert answer_schema["type"] == "array"
        assert answer_schema["items"]["required"] == ["instrument", "x1", "y1", "w", "h"]

    def test_vllm_direct_answer_contract_allows_empty_collection_for_triplet_detection(self):
        contract = VLLMDirectAnswerContract(backend="xgrammar")
        contract.set_runtime_context({"metadata": {"task": "triplet_detection"}})
        schema = contract.request_kwargs([])["extra_body"]["guided_json"]

        answer_schema = schema["properties"]["answer"]
        assert answer_schema == {
            "type": "array",
            "items": {"type": "string"},
        }

    def test_vllm_video_frames_become_image_blocks_when_vision_enabled(self):
        encoded_frame = base64.b64encode(b"video-frame-bytes").decode("ascii")
        agent = StubVLLMAgent(config={"vision": True})

        message = agent._obs_to_messages({
            "goal": "Inspect the current surgical frame.",
            "step": 0,
            "video_frames": [encoded_frame],
        })

        assert message["role"] == "user"
        assert isinstance(message["content"], list)
        assert message["content"][0]["type"] == "text"
        assert message["content"][1]["type"] == "image_url"
        assert message["content"][1]["image_url"]["url"] == (
            f"data:image/jpeg;base64,{encoded_frame}"
        )

    def test_vllm_video_frames_are_ignored_when_vision_is_disabled(self):
        encoded_frame = base64.b64encode(b"video-frame-bytes").decode("ascii")
        agent = StubVLLMAgent(config={"vision": False})

        message = agent._obs_to_messages({
            "goal": "Inspect the current surgical frame.",
            "step": 0,
            "video_frames": [encoded_frame],
        })

        assert message == {
            "role": "user",
            "content": "Inspect the current surgical frame.",
        }

    @pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY"),
        reason="Set OPENAI_API_KEY to run the live OpenAI integration test.",
    )
    def test_openai_live_api_smoke_cycle(self, tool_schemas):
        """Opt-in integration test for the real OpenAI API path.

        This validates the end-to-end smoke cycle:
        - API key pickup by the SDK
        - request construction through ``OpenAIAgent._call_llm``
        - parsing a real model response back into ``ActionCall``

        It is intentionally skipped by default so the regular test suite stays
        deterministic and offline.
        """

        agent = OpenAIAgent(
            config={
                "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                "temperature": 0.0,
                "max_tokens": 128,
                "n_retries": 1,
            }
        )

        obs = {
            "goal": "Look up the definition of trocar first, then answer.",
            "available_tools": [schema.to_dict() for schema in tool_schemas],
            "step": 0,
        }

        response = agent.act(obs)

        assert not response.is_error
        assert response.action in {"lookup", "submit"}
        assert isinstance(response.params, dict)


class TestClaudeAgent:
    @pytest.fixture
    def tool_schemas(self):
        env = surgagent.make("SurgAgentGym/SurgAgentGymEnv-v0")
        try:
            return env.tool_schemas
        finally:
            env.close()

    def test_claude_defaults_to_anthropic_structured_contract(self):
        agent = StubClaudeAgent()
        assert isinstance(agent._contract, AnthropicStructuredContract)

    def test_claude_uses_anthropic_direct_answer_contract_in_no_tool_mode(self):
        agent = StubClaudeAgent(config={"no_tool": True})
        assert isinstance(agent._contract, AnthropicDirectAnswerContract)

    def test_claude_structured_contract_request_kwargs(self, tool_schemas):
        contract = AnthropicStructuredContract()
        contract.set_reasoning_mode("on")

        kwargs = contract.request_kwargs(tool_schemas)

        assert kwargs["tool_choice"] == {"type": "tool", "name": "emit_agent_step"}
        assert len(kwargs["tools"]) == 1
        tool = kwargs["tools"][0]
        assert tool["name"] == "emit_agent_step"
        schema = tool["input_schema"]
        # Anthropic shares the OpenAIStructuredContract step-schema builder, so
        # the strict-mode shape (anyOf branches + reasoning required when
        # enabled + additionalProperties: false) flows through identically.
        assert set(schema["required"]) == {"reasoning", "action_call"}
        assert schema["additionalProperties"] is False
        assert schema["properties"]["reasoning"]["type"] == "string"
        action_schema = schema["properties"]["action_call"]
        branches = action_schema["anyOf"] if "anyOf" in action_schema else [action_schema]
        assert [b["properties"]["action"]["enum"][0] for b in branches] == [
            schema.name for schema in tool_schemas
        ]

    def test_claude_structured_contract_parses_tool_use_to_agent_step(self):
        contract = AnthropicStructuredContract()
        contract.set_reasoning_mode("on")

        parsed = contract.parse(
            LLMResponse(
                content="ignored",
                tool_calls=[
                    {
                        "name": "emit_agent_step",
                        "input": {
                            "reasoning": "Need evidence first.",
                            "action_call": {"action": "lookup", "params": {"keyword": "trocar"}},
                        },
                    }
                ],
            )
        )

        assert isinstance(parsed, AgentStep)
        assert parsed.reasoning == "Need evidence first."
        assert parsed.action_call is not None
        assert parsed.action_call.action == "lookup"
        assert parsed.action_call.params == {"keyword": "trocar"}
        assert parsed.raw == (
            '{"reasoning": "Need evidence first.", "action_call": {"action": "lookup", '
            '"params": {"keyword": "trocar"}}}'
        )

    def test_claude_structured_contract_recovers_string_action_call_with_invoke_tail(self):
        # Observed Haiku failure mode: action_call serialized as a JSON
        # string with a trailing Llama-style </invoke> closer tag, which
        # breaks naive json.loads but is recoverable via the depth-aware
        # tail trimmer.
        contract = AnthropicStructuredContract()
        contract.set_reasoning_mode("on")

        parsed = contract.parse(
            LLMResponse(
                content="ignored",
                tool_calls=[
                    {
                        "name": "emit_agent_step",
                        "input": {
                            "reasoning": "look closer",
                            "action_call": (
                                '{"action": "perceive", "params": {"frame": "current", '
                                '"granularity": "coarse"}}\n</invoke>'
                            ),
                        },
                    }
                ],
            )
        )

        assert isinstance(parsed, AgentStep)
        assert parsed.action_call.action == "perceive"
        assert parsed.action_call.params == {"frame": "current", "granularity": "coarse"}

    def test_claude_structured_contract_recovers_string_action_call_with_extra_brace(self):
        # Observed Haiku failure mode: action_call serialized as JSON with
        # one over-closing brace (``...}}}``).
        contract = AnthropicStructuredContract()
        contract.set_reasoning_mode("on")

        parsed = contract.parse(
            LLMResponse(
                content="ignored",
                tool_calls=[
                    {
                        "name": "emit_agent_step",
                        "input": {
                            "reasoning": "fetch context",
                            "action_call": '{"action": "retrieve", "params": {"query": "trocar"}}}',
                        },
                    }
                ],
            )
        )

        assert isinstance(parsed, AgentStep)
        assert parsed.action_call.action == "retrieve"
        assert parsed.action_call.params == {"query": "trocar"}

    def test_claude_structured_contract_recovers_flat_action_and_params(self):
        # Observed Haiku failure mode: ``action`` and ``params`` lifted
        # to the top level of the payload alongside ``reasoning`` —
        # action_call missing entirely. Lift them into the expected shape.
        contract = AnthropicStructuredContract()
        contract.set_reasoning_mode("on")

        parsed = contract.parse(
            LLMResponse(
                content="ignored",
                tool_calls=[
                    {
                        "name": "emit_agent_step",
                        "input": {
                            "reasoning": "lift this",
                            "action": "perceive",
                            "params": {"frame": "current"},
                        },
                    }
                ],
            )
        )

        assert isinstance(parsed, AgentStep)
        assert parsed.action_call.action == "perceive"
        assert parsed.action_call.params == {"frame": "current"}

    def test_claude_structured_contract_infers_action_from_param_shape(self):
        # Observed Haiku failure mode: no ``action_call`` and no
        # ``action`` field — only the tool's params at the top level
        # (e.g. ``query``, ``knowledge_type``, ``source_type`` for
        # ``retrieve``). When exactly one registered tool's parameter
        # shape matches, infer that tool.
        contract = AnthropicStructuredContract()
        contract.set_reasoning_mode("on")
        contract.request_kwargs([
            ToolSchema(name="perceive", description="", parameters=[
                ParameterSchema(name="frame", type="string"),
                ParameterSchema(name="granularity", type="string"),
            ]),
            ToolSchema(name="retrieve", description="", parameters=[
                ParameterSchema(name="query", type="string", required=True),
                ParameterSchema(name="knowledge_type", type="string"),
                ParameterSchema(name="source_type", type="string"),
            ]),
        ])

        parsed = contract.parse(
            LLMResponse(
                content="ignored",
                tool_calls=[
                    {
                        "name": "emit_agent_step",
                        "input": {
                            "reasoning": "infer me",
                            "query": "trocar identification",
                            "knowledge_type": "declarative",
                            "source_type": "textbook",
                        },
                    }
                ],
            )
        )

        assert isinstance(parsed, AgentStep)
        assert parsed.action_call.action == "retrieve"
        assert parsed.action_call.params == {
            "query": "trocar identification",
            "knowledge_type": "declarative",
            "source_type": "textbook",
        }

    def test_claude_structured_contract_repair_prompt_is_specific(self):
        contract = AnthropicStructuredContract()
        contract.set_reasoning_mode("on")
        prompt = contract.repair_prompt("missing object field 'action_call'")
        assert "action_call" in prompt
        assert "OBJECT" in prompt
        assert "<invoke>" in prompt

    def test_claude_direct_answer_contract_request_kwargs(self):
        contract = AnthropicDirectAnswerContract()
        contract.set_reasoning_mode("on")
        contract.set_runtime_context({"metadata": {"task": "tool_detection"}})

        kwargs = contract.request_kwargs([])

        assert kwargs["tool_choice"] == {"type": "tool", "name": "emit_direct_answer"}
        tool = kwargs["tools"][0]
        assert tool["name"] == "emit_direct_answer"
        schema = tool["input_schema"]
        assert schema["required"] == ["reasoning", "answer"]
        assert schema["properties"]["reasoning"]["type"] == "string"
        answer_schema = schema["properties"]["answer"]
        assert answer_schema == {
            "type": "array",
            "items": {"type": "string"},
        }

    def test_claude_direct_answer_contract_parses_tool_use_to_parsed_text(self):
        contract = AnthropicDirectAnswerContract()
        contract.set_reasoning_mode("on")
        contract.set_runtime_context({"metadata": {"task": "tool_detection"}})

        parsed = contract.parse(
            LLMResponse(
                content="ignored",
                tool_calls=[
                    {
                        "name": "emit_direct_answer",
                        "input": {"reasoning": "Saw one grasper.", "answer": ["grasper"]},
                    }
                ],
            )
        )

        assert isinstance(parsed, ParsedText)
        assert parsed.reasoning == "Saw one grasper."
        assert parsed.text == '["grasper"]'
        assert parsed.raw == '{"reasoning": "Saw one grasper.", "answer": ["grasper"]}'

    def test_claude_response_content_prefers_tool_use_json_shape(self):
        response = SimpleNamespace(
            content=[
                SimpleNamespace(
                    type="tool_use",
                    id="toolu_1",
                    name="emit_agent_step",
                    input={"action_call": {"action": "lookup", "params": {"keyword": "clip"}}},
                )
            ]
        )

        assert StubClaudeAgent._response_tool_calls(response) == [
            {
                "id": "toolu_1",
                "name": "emit_agent_step",
                "input": {"action_call": {"action": "lookup", "params": {"keyword": "clip"}}},
                "type": "tool_use",
            }
        ]
        assert StubClaudeAgent._response_content(response) == (
            '{"action_call": {"action": "lookup", "params": {"keyword": "clip"}}}'
        )

    def test_claude_prompt_caching_enables_top_level_cache_control(self):
        class FakeMessages:
            def __init__(self):
                self.calls = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            type="tool_use",
                            id="toolu_1",
                            name="emit_agent_step",
                            input={"action_call": {"action": "lookup", "params": {"keyword": "clip"}}},
                        )
                    ],
                    usage=SimpleNamespace(
                        input_tokens=12,
                        output_tokens=4,
                        cache_creation_input_tokens=100,
                        cache_read_input_tokens=64,
                    ),
                )

        class FakeClient:
            def __init__(self):
                self.messages = FakeMessages()

        class StubClaudeAgent(ClaudeAgent):
            def _build_client(self):
                return FakeClient()

        agent = StubClaudeAgent(
            config={
                "model": "claude-haiku-4-5-20251001",
                "prompt_caching": {"ttl": "1h"},
            }
        )
        _, usage = agent._call_llm([{"role": "user", "content": "test"}])

        request = agent._client.messages.calls[0]
        assert request["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert usage["cache_creation_input_tokens"] == 100
        assert usage["cache_read_input_tokens"] == 64
