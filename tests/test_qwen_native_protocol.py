"""Qwen native tool calling, plus the conversation shapes it must not disturb.

The first class pins the legacy text protocol byte-for-byte: the native
message-assembly hooks default to the old behaviour, so any accidental change
to BaseAgent fails here first. The rest cover the native contract itself.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

from surgagent.agents.base import BaseAgent
from surgagent.agents.structured_output.base import LLMResponse
from surgagent.agents.structured_output.qwen_native import QwenNativeToolsContract
from surgagent.core.schema import (
    ActionCall,
    ActionParseError,
    AgentStep,
    ParameterSchema,
    ToolSchema,
)


def _perceive_schema():
    return ToolSchema(
        name="perceive",
        description="Inspect a frame region.",
        parameters=[
            ParameterSchema(name="frame", type="string", description="Frame id.", required=True),
            ParameterSchema(
                name="granularity",
                type="string",
                description="Overlay detail level.",
                enum=["coarse", "fine"],
                default="coarse",
            ),
        ],
    )


def _submit_schema():
    return ToolSchema(
        name="submit",
        description="Submit the final answer.",
        params_schema_override={
            "type": "object",
            "properties": {"answer": {"type": "array", "items": {"type": "string"}}},
            "required": ["answer"],
        },
    )


def _tool_call(name, arguments, call_id="call_abc"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


class ScriptedAgent(BaseAgent):
    """Text-protocol double returning a scripted sequence of raw completions."""

    def __init__(self, scripted):
        super().__init__(config={"n_retries": 2})
        self._scripted = list(scripted)

    def _call_llm(self, messages, **_):
        return LLMResponse(content=self._scripted.pop(0)), {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }


class TestLegacyConversationShapeUnchanged:
    def test_multi_step_episode_with_repair_is_byte_identical(self):
        perceive = '{"action": "perceive", "params": {"frame": "current"}}'
        submit = '{"action": "submit", "params": {"answer": "grasper"}}'
        agent = ScriptedAgent([perceive, "not json", submit])

        assert agent.act({"goal": "Identify the tool.", "available_tools": [], "step": 0}).action == "perceive"
        assert agent.act({"output": "perceive result text", "available_tools": [], "step": 1}).action == "submit"

        parse_reason = "No JSON object found in: 'not json'"
        assert agent._conversation == [
            {"role": "system", "content": agent._build_system_prompt([])},
            {"role": "user", "content": "Identify the tool."},
            {"role": "assistant", "content": perceive},
            {
                "role": "user",
                "content": (
                    "Task reminder (stay consistent with the answer shape and "
                    "candidates you framed on your first turn):\nIdentify the tool.\n"
                    "Last tool output:\nperceive result text\n"
                    "Step: 1"
                ),
            },
            {"role": "assistant", "content": "not json"},
            {"role": "user", "content": agent._contract.repair_prompt(parse_reason)},
            {"role": "assistant", "content": submit},
        ]

    def test_action_call_call_id_defaults_to_none_and_stays_out_of_dict(self):
        parsed = ActionCall.parse('{"action": "perceive", "params": {"frame": "current"}}')
        assert isinstance(parsed, ActionCall)
        assert parsed.call_id is None

        tagged = ActionCall(action="perceive", params={"frame": "current"}, call_id="call_abc")
        assert tagged.to_dict() == {"action": "perceive", "params": {"frame": "current"}}


class TestQwenNativeRequestKwargs:
    @staticmethod
    def _contract(reasoning="on"):
        c = QwenNativeToolsContract()
        c.set_reasoning_mode(reasoning)
        return c

    def test_tools_are_declared_through_the_tools_parameter(self):
        kwargs = self._contract().request_kwargs([_perceive_schema(), _submit_schema()])

        assert [t["function"]["name"] for t in kwargs["tools"]] == ["perceive", "submit"]
        assert kwargs["tools"][0]["type"] == "function"
        assert kwargs["tools"][0]["function"]["description"] == "Inspect a frame region."
        params = kwargs["tools"][0]["function"]["parameters"]
        assert params["properties"]["granularity"]["enum"] == ["coarse", "fine"]
        assert params["required"] == ["frame"]

    def test_submit_params_schema_override_flows_into_function_parameters(self):
        kwargs = self._contract().request_kwargs([_perceive_schema(), _submit_schema()])
        submit_params = kwargs["tools"][1]["function"]["parameters"]
        assert submit_params["properties"]["answer"] == {"type": "array", "items": {"type": "string"}}

    def test_model_chooses_the_tool_and_only_one_per_step(self):
        kwargs = self._contract().request_kwargs([_perceive_schema(), _submit_schema()])
        assert kwargs["tool_choice"] == "auto"
        assert kwargs["parallel_tool_calls"] is False

    def test_guided_json_is_never_sent(self):
        # guided_json is mutually exclusive with the hermes tool parser.
        kwargs = self._contract().request_kwargs([_perceive_schema(), _submit_schema()])
        assert "extra_body" not in kwargs

    def test_force_submit_window_pins_named_tool_choice(self):
        kwargs = self._contract().request_kwargs([_submit_schema()])
        assert kwargs["tool_choice"] == {"type": "function", "function": {"name": "submit"}}
        assert kwargs["parallel_tool_calls"] is False

    def test_no_tools_means_no_native_kwargs(self):
        assert self._contract().request_kwargs([]) == {}

    def test_system_prompt_carries_neither_tool_text_nor_reason_first_nudge(self):
        suffix = self._contract().system_prompt_suffix([_perceive_schema(), _submit_schema()])
        assert "Available tools:" not in suffix
        assert "[perceive]" not in suffix
        # A Thinking model needs no instruction to reason before acting.
        assert "before each tool call" not in suffix.lower()


class TestQwenNativeParse:
    @staticmethod
    def _contract(reasoning="on"):
        c = QwenNativeToolsContract()
        c.set_reasoning_mode(reasoning)
        return c

    def test_reasoning_comes_from_reasoning_content(self):
        step = self._contract().parse(
            LLMResponse(
                content=None,
                reasoning_content="The tip is occluded; inspect it before answering.",
                tool_calls=[_tool_call("perceive", '{"frame": "current", "granularity": "fine"}')],
            )
        )
        assert isinstance(step, AgentStep)
        assert step.reasoning == "The tip is occluded; inspect it before answering."
        assert step.action_call.action == "perceive"
        assert step.action_call.params == {"frame": "current", "granularity": "fine"}
        assert step.action_call.call_id == "call_abc"

    def test_content_is_never_used_as_reasoning(self):
        # The qwen3 reasoning parser moves <think> out of content; stray content
        # must not be mistaken for the rationale.
        step = self._contract().parse(
            LLMResponse(
                content="stray text the parser left behind",
                reasoning_content=None,
                tool_calls=[_tool_call("perceive", '{"frame": "current"}')],
            )
        )
        assert isinstance(step, AgentStep)
        assert step.reasoning is None

    def test_reasoning_off_ignores_reasoning_content(self):
        step = self._contract(reasoning="off").parse(
            LLMResponse(
                content=None,
                reasoning_content="thinking...",
                tool_calls=[_tool_call("submit", '{"answer": ["grasper"]}')],
            )
        )
        assert isinstance(step, AgentStep)
        assert step.reasoning is None

    def test_text_only_reply_is_a_parse_error(self):
        result = self._contract().parse(LLMResponse(content="I think it is a grasper."))
        assert isinstance(result, ActionParseError)
        assert "prose instead of calling a tool" in result.reason

    def test_multiple_tool_calls_are_rejected(self):
        result = self._contract().parse(
            LLMResponse(
                content=None,
                tool_calls=[
                    _tool_call("perceive", "{}", call_id="call_1"),
                    _tool_call("submit", '{"answer": []}', call_id="call_2"),
                ],
            )
        )
        assert isinstance(result, ActionParseError)
        assert "exactly one tool call" in result.reason

    def test_invalid_and_non_object_arguments_are_parse_errors(self):
        bad_json = self._contract().parse(
            LLMResponse(content=None, tool_calls=[_tool_call("perceive", '{"frame": ')])
        )
        assert isinstance(bad_json, ActionParseError)
        assert "not valid JSON" in bad_json.reason

        not_object = self._contract().parse(
            LLMResponse(content=None, tool_calls=[_tool_call("submit", '["grasper"]')])
        )
        assert isinstance(not_object, ActionParseError)
        assert "must be a JSON object" in not_object.reason

    def test_empty_arguments_default_to_empty_params(self):
        step = self._contract().parse(
            LLMResponse(content=None, tool_calls=[_tool_call("perceive", "")])
        )
        assert isinstance(step, AgentStep)
        assert step.action_call.params == {}

    def test_sdk_object_tool_calls_are_normalized(self):
        call = SimpleNamespace(
            id="call_xyz",
            type="function",
            function=SimpleNamespace(name="perceive", arguments='{"frame": "current"}'),
        )
        step = self._contract().parse(LLMResponse(content=None, tool_calls=[call]))
        assert isinstance(step, AgentStep)
        assert step.action_call.call_id == "call_xyz"


class ScriptedQwenAgent(BaseAgent):
    """BaseAgent double driving the Qwen native contract."""

    def __init__(self, responses, n_retries=2, reasoning_mode="on"):
        # BaseAgent drives the contract's reasoning mode from config, so it has
        # to be set here rather than on the contract.
        super().__init__(
            config={"n_retries": n_retries, "reasoning_mode": reasoning_mode},
            contract=QwenNativeToolsContract(),
        )
        self._responses = list(responses)
        self.seen_kwargs = []

    def _call_llm(self, messages, **extra_kwargs):
        self.seen_kwargs.append(extra_kwargs)
        return self._responses.pop(0), {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}


class TestQwenNativeConversationShape:
    def test_episode_follows_the_native_tool_calling_protocol(self):
        tools = [_perceive_schema(), _submit_schema()]
        agent = ScriptedQwenAgent([
            LLMResponse(
                content=None,
                reasoning_content="Need a closer look first.",
                tool_calls=[_tool_call("perceive", '{"frame": "current"}', call_id="call_1")],
            ),
            LLMResponse(
                content=None,
                reasoning_content="The overlay shows a grasper.",
                tool_calls=[_tool_call("submit", '{"answer": ["grasper"]}', call_id="call_2")],
            ),
        ])

        first = agent.act({"goal": "Identify the tool.", "available_tools": tools, "step": 0})
        assert first.action == "perceive"
        assert first.reasoning == "Need a closer look first."

        second = agent.act({"output": "overlay ready", "available_tools": tools, "step": 1})
        assert second.action == "submit"

        roles = [m["role"] for m in agent._conversation]
        assert roles == ["system", "user", "assistant", "tool", "user", "assistant"]

        # The assistant turn keeps its tool_calls; the thinking is not replayed.
        assistant_0 = agent._conversation[2]
        assert assistant_0["tool_calls"] == [
            _tool_call("perceive", '{"frame": "current"}', call_id="call_1")
        ]
        assert "reasoning_content" not in assistant_0

        # The tool result is a protocol message paired to the call id.
        assert agent._conversation[3] == {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "overlay ready",
        }

        # The user turn keeps only the task scaffold.
        user_1 = agent._conversation[4]
        assert "Last tool output:" not in user_1["content"]
        assert "Task reminder" in user_1["content"]
        assert "Step: 1" in user_1["content"]

        for kwargs in agent.seen_kwargs:
            assert [t["function"]["name"] for t in kwargs["tools"]] == ["perceive", "submit"]
            assert "extra_body" not in kwargs

    def test_rejected_tool_calls_are_answered_with_tool_messages(self):
        tools = [_perceive_schema(), _submit_schema()]
        agent = ScriptedQwenAgent([
            LLMResponse(
                content=None,
                tool_calls=[
                    _tool_call("perceive", "{}", call_id="call_1"),
                    _tool_call("submit", '{"answer": []}', call_id="call_2"),
                ],
            ),
            LLMResponse(
                content=None,
                tool_calls=[_tool_call("submit", '{"answer": ["grasper"]}', call_id="call_3")],
            ),
        ])

        assert agent.act({"goal": "Identify the tool.", "available_tools": tools, "step": 0}).action == "submit"

        roles = [m["role"] for m in agent._conversation]
        # Every recorded call must be answered before the retry.
        assert roles == ["system", "user", "assistant", "tool", "tool", "assistant"]
        assert agent._conversation[3]["tool_call_id"] == "call_1"
        assert agent._conversation[4]["tool_call_id"] == "call_2"

    def test_text_only_reply_needs_a_retry_to_recover(self):
        """Why the native config sets n_retries >= 2."""
        def responses():
            return [
                LLMResponse(content="It is a grasper.", tool_calls=None),
                LLMResponse(content=None, tool_calls=[_tool_call("submit", '{"answer": ["grasper"]}')]),
            ]

        tools = [_perceive_schema(), _submit_schema()]
        one = ScriptedQwenAgent(responses(), n_retries=1).act(
            {"goal": "g", "available_tools": tools, "step": 0}
        )
        assert one.is_error  # no retry -> the stray text reply kills the step

        two = ScriptedQwenAgent(responses(), n_retries=2).act(
            {"goal": "g", "available_tools": tools, "step": 0}
        )
        assert two.action == "submit"


class TestQwenNativeMalformedToolCallReplay:
    """A malformed tool call must not 400 the next request (the C1 crash)."""

    @staticmethod
    def _contract():
        c = QwenNativeToolsContract()
        c.set_reasoning_mode("on")
        return c

    def test_malformed_arguments_are_coerced_before_replay(self):
        # The model emitted invalid-JSON arguments; parse rejects it.
        bad = LLMResponse(
            content=None,
            tool_calls=[_tool_call("perceive", "None", call_id="call_1")],
        )
        contract = self._contract()
        assert isinstance(contract.parse(bad), ActionParseError)

        # The repair replay must carry valid-JSON arguments so vLLM's
        # json.loads over the history does not 400 the retry.
        msgs = contract.repair_messages(bad, "bad args")
        assistant = msgs[0]
        replayed_args = assistant["tool_calls"][0]["function"]["arguments"]
        json.loads(replayed_args)  # must not raise
        assert replayed_args == "{}"
        # And the rejected call is answered by a paired tool message.
        assert msgs[1]["role"] == "tool"
        assert msgs[1]["tool_call_id"] == "call_1"

    def test_valid_arguments_are_left_untouched(self):
        good = LLMResponse(
            content=None,
            tool_calls=[_tool_call("perceive", '{"frame": "current"}', call_id="call_1")],
        )
        assistant = self._contract().assistant_message(good)
        assert assistant["tool_calls"][0]["function"]["arguments"] == '{"frame": "current"}'


class TestWebSearchToolInNativeContract:
    """C2W: the web_search tool schema must flow into the native tools param."""

    def test_web_search_schema_flows_into_tools_param(self):
        from envs.surgagentgym.tools.web_search import WebSearchTool

        schema = ToolSchema(
            name=WebSearchTool.name,
            description=WebSearchTool.description,
            parameters=list(WebSearchTool.parameters),
        )
        contract = QwenNativeToolsContract()
        kwargs = contract.request_kwargs([_perceive_schema(), schema, _submit_schema()])

        names = [t["function"]["name"] for t in kwargs["tools"]]
        assert names == ["perceive", "web_search", "submit"]

        ws = kwargs["tools"][1]["function"]
        params = ws["parameters"]
        assert params["required"] == ["query"]
        assert params["properties"]["mode"]["enum"] == ["snippet", "full", "summary"]
        # Three tools on offer: the model chooses, one call per step.
        assert kwargs["tool_choice"] == "auto"
        assert kwargs["parallel_tool_calls"] is False

    def test_web_search_call_parses_like_any_native_call(self):
        contract = QwenNativeToolsContract()
        contract.set_reasoning_mode("on")
        step = contract.parse(
            LLMResponse(
                content=None,
                reasoning_content="I do not know the CVS criteria; search the web first.",
                tool_calls=[_tool_call(
                    "web_search",
                    '{"query": "critical view of safety criteria", "mode": "summary"}',
                )],
            )
        )
        assert isinstance(step, AgentStep)
        assert step.action_call.action == "web_search"
        assert step.action_call.params == {
            "query": "critical view of safety criteria",
            "mode": "summary",
        }
        assert step.reasoning.startswith("I do not know the CVS criteria")


class TestTruncationIsNotMistakenForRefusal:
    """finish_reason splits "did not finish" from "would not act".

    Both arrive with no tool call, so without finish_reason a truncated
    Thinking turn gets a repair prompt asking it to call a tool — the one
    thing it was already trying to do when the budget ran out.
    """

    @staticmethod
    def _contract():
        c = QwenNativeToolsContract()
        c.set_reasoning_mode("on")
        return c

    def test_truncated_turn_is_reported_as_truncation(self):
        result = self._contract().parse(
            LLMResponse(content="1. Required answer format: the answer must be",
                        tool_calls=None, finish_reason="length")
        )
        assert isinstance(result, ActionParseError)
        assert "token budget" in result.reason
        assert "finish_reason=length" in result.reason

    def test_refusal_keeps_the_original_diagnosis(self):
        result = self._contract().parse(
            LLMResponse(content="I think it is a grasper.",
                        tool_calls=None, finish_reason="stop")
        )
        assert isinstance(result, ActionParseError)
        assert "prose instead of calling a tool" in result.reason

    def test_the_two_causes_get_different_repairs(self):
        contract = self._contract()
        truncated = contract.parse(
            LLMResponse(content="cut off mid-", tool_calls=None, finish_reason="length")
        )
        refused = contract.parse(
            LLMResponse(content="it is a grasper", tool_calls=None, finish_reason="stop")
        )
        trunc_repair = contract.repair_prompt(truncated.reason)
        refuse_repair = contract.repair_prompt(refused.reason)

        # Truncation: tell it to spend the budget differently, not to "call a tool".
        assert "cut off" in trunc_repair
        assert "Keep your reasoning short" in trunc_repair
        # Refusal: formatting correction, and submit is named as a valid move.
        assert "calling exactly one of the provided tools" in refuse_repair
        assert "submit is one of those tools" in refuse_repair
        assert trunc_repair != refuse_repair

    def test_missing_finish_reason_falls_back_to_refusal_diagnosis(self):
        # Backends that do not report finish_reason must keep working.
        result = self._contract().parse(LLMResponse(content="hello", tool_calls=None))
        assert isinstance(result, ActionParseError)
        assert "prose instead of calling a tool" in result.reason

    def test_truncated_flag_reads_finish_reason(self):
        assert LLMResponse(finish_reason="length").truncated is True
        assert LLMResponse(finish_reason="stop").truncated is False
        assert LLMResponse().truncated is False

    def test_a_truncated_turn_that_still_carried_a_tool_call_is_honoured(self):
        # Truncation after the call is complete is not a failure.
        step = self._contract().parse(
            LLMResponse(
                content=None, reasoning_content="thought",
                tool_calls=[_tool_call("perceive", '{"frame": "current"}')],
                finish_reason="length",
            )
        )
        assert isinstance(step, AgentStep)
        assert step.action_call.action == "perceive"


class TestNativeFrameLocalization:
    """The native contract opts into the grounding contracts' bbox pipeline.

    Qwen3-VL writes box coordinates as [0, 1000] xyxy integers — asking it
    for [0, 1] xywh floats produced guessed round numbers (0 of 20 sweep
    episodes cleared IoU 0.5 unaided; the grounding contract averaged 0.284
    on the same frames vs 0.117). The class attributes below are read
    generically by BatchRunner (perceive frame + submit schema) and by
    scripts.run_batch (eval-time bbox_convention stamp), so declaring them
    is the entire opt-in.
    """

    def test_declares_the_qwen3_native_frame(self):
        c = QwenNativeToolsContract()
        assert c.COORD_CONVENTION == "qwen_normalized_1000"
        assert c.PERCEIVE_BBOX_CONVENTION == "normalized_1000"
        assert c.SMART_RESIZE_FACTOR == 32  # Qwen3-VL: patch 16 x merge 2
        assert c.TEMPLATE_SUFFIX == "qwen_native"

    @staticmethod
    def _data_root(tmp_path):
        d = tmp_path / "cholect50"
        (d / "templates").mkdir(parents=True)
        (d / "labels").mkdir()
        (d / "templates" / "tool_localization_qwen_native.txt").write_text(
            "During {surgery_type}: box each instance.\n"
            'Answer: [{"bbox_2d": [x1, y1, x2, y2], "label": "<label>"}]\n'
            "Labels:\n{labels}\n",
            encoding="utf-8",
        )
        (d / "labels" / "tool_localization.txt").write_text(
            "grasper\nhook\n", encoding="utf-8"
        )
        return tmp_path

    def test_swaps_the_goal_when_a_native_template_ships(self, tmp_path):
        c = QwenNativeToolsContract()
        c.set_data_root(self._data_root(tmp_path))
        obs = {
            "goal": "DEFAULT [0,1] GOAL",
            "metadata": {
                "dataset": "cholect50",
                "task": "tool_localization",
                "surgery_type": "laparoscopic cholecystectomy",
            },
        }
        c.set_runtime_context(obs)
        assert obs["goal"] != "DEFAULT [0,1] GOAL"
        assert "bbox_2d" in obs["goal"]
        assert "laparoscopic cholecystectomy" in obs["goal"]
        assert "grasper\nhook" in obs["goal"]
        assert "{labels}" not in obs["goal"]
        assert "{surgery_type}" not in obs["goal"]

    def test_everything_else_keeps_the_default_goal(self, tmp_path):
        c = QwenNativeToolsContract()
        c.set_data_root(self._data_root(tmp_path))
        for metadata in (
            # task with no native template
            {"dataset": "cholect50", "task": "phase_recognition"},
            # dataset that ships nothing
            {"dataset": "heichole", "task": "tool_localization"},
            # no task metadata at all (later steps)
            {},
        ):
            obs = {"goal": "DEFAULT", "metadata": metadata}
            c.set_runtime_context(obs)
            assert obs["goal"] == "DEFAULT", metadata

    def test_without_a_data_root_the_hook_is_inert(self):
        c = QwenNativeToolsContract()  # run_batch never called set_data_root
        obs = {
            "goal": "DEFAULT",
            "metadata": {"dataset": "cholect50", "task": "tool_localization"},
        }
        c.set_runtime_context(obs)
        assert obs["goal"] == "DEFAULT"
