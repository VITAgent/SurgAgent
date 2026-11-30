"""Tests for surgagent/core/schema.py — the orchestration schema."""

import pytest
from surgagent.core.schema import (
    ActionCall,
    ActionParseError,
    AgentStep,
    EpisodeRecord,
    ObservationSchema,
    ParameterSchema,
    RewardSpec,
    StepRecord,
    ToolSchema,
    ValidationResult,
)


# ──────────────────────────────────────────────────────────────────────────────
# ParameterSchema
# ──────────────────────────────────────────────────────────────────────────────

class TestParameterSchema:
    def test_valid_string(self):
        p = ParameterSchema(name="q", type="string", required=True)
        assert p.validate("hello") == []

    def test_type_mismatch(self):
        p = ParameterSchema(name="q", type="string")
        errors = p.validate(42)
        assert len(errors) == 1
        assert "string" in errors[0]

    def test_int_coerced_for_float(self):
        p = ParameterSchema(name="x", type="float")
        assert p.validate(3) == []          # int 3 is acceptable as float

    def test_enum_valid(self):
        p = ParameterSchema(name="mode", type="string", enum=["a", "b"])
        assert p.validate("a") == []

    def test_enum_invalid(self):
        p = ParameterSchema(name="mode", type="string", enum=["a", "b"])
        errors = p.validate("c")
        assert any("enum" in e.lower() or "one of" in e.lower() for e in errors)

    def test_to_json_schema_keys(self):
        p = ParameterSchema(name="k", type="integer", description="A count.", required=True)
        js = p.to_json_schema()
        assert js["type"] == "integer"
        assert js["description"] == "A count."

    def test_to_text_contains_name(self):
        p = ParameterSchema(name="keyword", type="string", required=True)
        assert "keyword" in p.to_text()
        assert "required" in p.to_text()

    def test_to_dict_roundtrip(self):
        p = ParameterSchema(name="x", type="float", description="desc", required=True, default=1.0)
        d = p.to_dict()
        assert d["name"] == "x"
        assert d["default"] == 1.0


# ──────────────────────────────────────────────────────────────────────────────
# ToolSchema
# ──────────────────────────────────────────────────────────────────────────────

class TestToolSchema:
    @pytest.fixture
    def lookup_schema(self):
        return ToolSchema(
            name="lookup",
            description="Look up a concept.",
            parameters=[
                ParameterSchema(name="keyword", type="string", required=True),
                ParameterSchema(name="top_k", type="integer", required=False, default=3),
            ],
        )

    def test_validate_ok(self, lookup_schema):
        result = lookup_schema.validate_params({"keyword": "trocar"})
        assert result.ok

    def test_validate_missing_required(self, lookup_schema):
        result = lookup_schema.validate_params({})
        assert not result.ok
        assert any("keyword" in e for e in result.errors)

    def test_validate_wrong_type(self, lookup_schema):
        result = lookup_schema.validate_params({"keyword": 123})
        assert not result.ok

    def test_validate_extra_param_is_warning(self, lookup_schema):
        result = lookup_schema.validate_params({"keyword": "x", "unknown": True})
        assert result.ok                          # extra → warning, not error
        assert any("unexpected" in w.lower() for w in result.warnings)

    def test_to_text_contains_name_and_params(self, lookup_schema):
        text = lookup_schema.to_text()
        assert "[lookup]" in text
        assert "keyword" in text
        assert "top_k" in text

    def test_to_json_schema_structure(self, lookup_schema):
        js = lookup_schema.to_json_schema()
        assert js["type"] == "object"
        assert "keyword" in js["properties"]
        assert "keyword" in js.get("required", [])

    def test_to_openai_function(self, lookup_schema):
        fn = lookup_schema.to_openai_function()
        assert fn["type"] == "function"
        assert fn["function"]["name"] == "lookup"
        assert "parameters" in fn["function"]

    def test_to_dict_and_from_dict(self, lookup_schema):
        d = lookup_schema.to_dict()
        restored = ToolSchema.from_dict(d)
        assert restored.name == lookup_schema.name
        assert len(restored.parameters) == len(lookup_schema.parameters)
        assert restored.parameters[0].name == "keyword"


# ──────────────────────────────────────────────────────────────────────────────
# ValidationResult
# ──────────────────────────────────────────────────────────────────────────────

class TestValidationResult:
    def test_ok_when_no_errors(self):
        assert ValidationResult().ok

    def test_not_ok_when_errors(self):
        assert not ValidationResult(errors=["bad"]).ok

    def test_str_ok(self):
        assert str(ValidationResult()) == "OK"

    def test_str_with_errors(self):
        r = ValidationResult(errors=["missing param"], warnings=["extra key"])
        text = str(r)
        assert "missing param" in text
        assert "extra key" in text


# ──────────────────────────────────────────────────────────────────────────────
# ActionCall.parse
# ──────────────────────────────────────────────────────────────────────────────

class TestActionCall:
    def test_parse_json_ignores_reasoning_key(self):
        raw = '{"reasoning": "Need evidence first.", "action": "lookup", "params": {"keyword": "trocar"}}'
        result = ActionCall.parse(raw)
        assert isinstance(result, ActionCall)
        assert result.action == "lookup"
        assert result.params == {"keyword": "trocar"}

    def test_parse_bare_json(self):
        raw = '{"action": "lookup", "params": {"keyword": "trocar"}}'
        result = ActionCall.parse(raw)
        assert isinstance(result, ActionCall)
        assert result.action == "lookup"
        assert result.params == {"keyword": "trocar"}

    def test_parse_markdown_fence(self):
        raw = '```json\n{"action": "submit", "params": {"answer": "CO2"}}\n```'
        result = ActionCall.parse(raw)
        assert isinstance(result, ActionCall)
        assert result.action == "submit"

    def test_parse_empty_params(self):
        raw = '{"action": "done", "params": {}}'
        result = ActionCall.parse(raw)
        assert isinstance(result, ActionCall)
        assert result.params == {}

    def test_parse_no_json(self):
        result = ActionCall.parse("I don't know.")
        assert isinstance(result, ActionParseError)

    def test_parse_missing_action(self):
        result = ActionCall.parse('{"tool": "lookup", "params": {}}')
        assert isinstance(result, ActionParseError)
        assert "action" in result.reason.lower()

    def test_parse_params_not_dict(self):
        result = ActionCall.parse('{"action": "lookup", "params": "bad"}')
        assert isinstance(result, ActionParseError)

    def test_to_dict(self):
        ac = ActionCall(action="lookup", params={"k": "v"})
        assert ac.to_dict() == {
            "action": "lookup",
            "params": {"k": "v"},
        }

    def test_str(self):
        ac = ActionCall(action="lookup", params={"keyword": "trocar"})
        assert "lookup" in str(ac)
        assert "trocar" in str(ac)


class TestAgentStep:
    def test_agent_step_holds_reasoning_outside_action(self):
        step = AgentStep(
            reasoning="Need evidence first.",
            action_call=ActionCall(action="lookup", params={"keyword": "trocar"}),
            raw='Reasoning: Need evidence first.\n{"action":"lookup","params":{"keyword":"trocar"}}',
        )
        assert step.reasoning == "Need evidence first."
        assert step.action_call is not None
        assert step.action_call.to_dict() == {
            "action": "lookup",
            "params": {"keyword": "trocar"},
        }


# ──────────────────────────────────────────────────────────────────────────────
# Integration: schema flows end-to-end through the toolbox + engine
# ──────────────────────────────────────────────────────────────────────────────

class TestSchemaIntegration:
    @staticmethod
    def _register_validation_tool(env):
        # Validation tests should not depend on a retired production lookup tool.
        from surgagent.toolbox.base import BaseTool, ToolResult

        class LookupFixture(BaseTool):
            name = "lookup"
            parameters = [ParameterSchema(name="keyword", type="string", required=True)]

            def execute(self, keyword):
                return ToolResult(output=keyword)

        env.toolbox.register(LookupFixture())

    def test_toolbox_schemas_returns_tool_schemas(self):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        import envs  # noqa: F401
        import surgagent
        env = surgagent.make("SurgAgentGym/SurgAgentGymEnv-v0")
        schemas = env.toolbox.schemas()
        assert all(isinstance(s, ToolSchema) for s in schemas)
        names = [s.name for s in schemas]
        assert "perceive" in names and "submit" in names
        env.close()

    def test_step_engine_rejects_wrong_type(self):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        import envs  # noqa: F401
        import surgagent
        env = surgagent.make("SurgAgentGym/SurgAgentGymEnv-v0")
        env.reset()
        self._register_validation_tool(env)
        # keyword should be a string, pass an int → validation error
        obs, reward, terminated, truncated, info = env.step("lookup", keyword=999)
        assert info["tool_success"] is False
        assert len(info["validation_errors"]) > 0
        assert any("keyword" in error for error in info["validation_errors"])
        env.close()

    def test_step_engine_warns_on_extra_param(self):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        import envs  # noqa: F401
        import surgagent
        env = surgagent.make("SurgAgentGym/SurgAgentGymEnv-v0")
        env.reset()
        self._register_validation_tool(env)
        obs, reward, terminated, truncated, info = env.step(
            "lookup", keyword="trocar", undeclared_param="x"
        )
        assert info["tool_success"] is True   # warning, not error
        assert len(info["validation_warnings"]) > 0
        env.close()

    def test_obs_available_tools_are_serialised_dicts(self):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        import envs  # noqa: F401
        import surgagent
        env = surgagent.make("SurgAgentGym/SurgAgentGymEnv-v0")
        obs, _ = env.reset()
        tools = obs["available_tools"]
        assert isinstance(tools, list)
        assert all(isinstance(t, dict) for t in tools)
        # Can round-trip back to ToolSchema
        schemas = [ToolSchema.from_dict(t) for t in tools]
        assert all(isinstance(s, ToolSchema) for s in schemas)
        env.close()


# ──────────────────────────────────────────────────────────────────────────────
# ObservationSchema
# ──────────────────────────────────────────────────────────────────────────────

class TestObservationSchema:
    def _valid_obs(self):
        return {
            "goal": "What is X?",
            "available_tools": [{"name": "submit"}],
            "chat_messages": [],
            "step": 0,
            "elapsed_time": 0.1,
        }

    def test_base_has_five_fields(self):
        schema = ObservationSchema.base()
        assert len(schema.fields) == 5
        assert schema.field_names() == ["goal", "available_tools", "chat_messages", "step", "elapsed_time"]

    def test_base_valid_obs(self):
        result = ObservationSchema.base().validate(self._valid_obs())
        assert result.ok

    def test_missing_required_field(self):
        obs = self._valid_obs()
        del obs["goal"]
        result = ObservationSchema.base().validate(obs)
        assert not result.ok
        assert any("goal" in e for e in result.errors)

    def test_extra_field_is_warning(self):
        obs = {**self._valid_obs(), "image": b"bytes"}
        result = ObservationSchema.base().validate(obs)
        assert result.ok  # no hard errors
        assert any("image" in w for w in result.warnings)

    def test_with_extra_adds_fields(self):
        extra = ParameterSchema(name="image", type="any", description="Surgical frame.")
        schema = ObservationSchema.with_extra(extra)
        assert len(schema.fields) == 6
        assert "image" in schema.field_names()

    def test_with_extra_valid_when_field_present(self):
        extra = ParameterSchema(name="image", type="any", description="Surgical frame.", required=True)
        schema = ObservationSchema.with_extra(extra)
        obs = {**self._valid_obs(), "image": "frame.png"}
        assert schema.validate(obs).ok

    def test_with_extra_error_when_required_missing(self):
        extra = ParameterSchema(name="image", type="any", description="Surgical frame.", required=True)
        schema = ObservationSchema.with_extra(extra)
        result = schema.validate(self._valid_obs())
        assert not result.ok
        assert any("image" in e for e in result.errors)

    def test_to_dict(self):
        d = ObservationSchema.base().to_dict()
        assert "fields" in d
        assert len(d["fields"]) == 5


# ──────────────────────────────────────────────────────────────────────────────
# RewardSpec
# ──────────────────────────────────────────────────────────────────────────────

class TestRewardSpec:
    def test_default_is_unknown(self):
        spec = RewardSpec()
        assert spec.type == "unknown"
        assert spec.terminal is True
        assert spec.stepwise is False

    def test_binary_spec(self):
        spec = RewardSpec(type="binary", range=(0.0, 1.0), terminal=True, stepwise=False)
        assert spec.type == "binary"

    def test_to_dict(self):
        spec = RewardSpec(type="binary", range=(0.0, 1.0), description="test")
        d = spec.to_dict()
        assert d["type"] == "binary"
        assert d["range"] == [0.0, 1.0]
        assert d["description"] == "test"

    def test_all_types_accepted(self):
        for t in ("binary", "continuous", "sparse", "dense", "shaped", "unknown"):
            spec = RewardSpec(type=t)
            assert spec.type == t


# ──────────────────────────────────────────────────────────────────────────────
# StepRecord
# ──────────────────────────────────────────────────────────────────────────────

class TestStepRecord:
    def _make_record(self, **kwargs):
        defaults = dict(
            step=0,
            action=ActionCall(action="lookup", params={"keyword": "x"}),
            reasoning="Need evidence first.",
            observation={"goal": "q", "step": 0},
            reward=0.0,
            terminated=False,
            truncated=False,
        )
        defaults.update(kwargs)
        return StepRecord(**defaults)

    def test_done_false_by_default(self):
        r = self._make_record()
        assert r.done is False

    def test_done_when_terminated(self):
        r = self._make_record(terminated=True)
        assert r.done is True

    def test_done_when_truncated(self):
        r = self._make_record(truncated=True)
        assert r.done is True

    def test_to_dict_keys(self):
        r = self._make_record()
        d = r.to_dict()
        assert "step" in d
        assert "reasoning" in d
        assert "action" in d
        assert "direct_answer" in d
        assert "raw_request" in d
        assert "raw_response" in d
        assert "reward" in d
        assert "validation_errors" in d
        assert "validation_warnings" in d
        assert "tool_error" in d
        assert "tool_metadata" in d

    def test_to_dict_action_serialised(self):
        ac = ActionCall(action="submit", params={"answer": "x"})
        r = self._make_record(action=ac)
        d = r.to_dict()
        assert d["action"] == {"action": "submit", "params": {"answer": "x"}}
        assert d["reasoning"] == "Need evidence first."

    def test_to_dict_none_action(self):
        r = self._make_record(action=None, raw_response="bad output", error="parse failed")
        d = r.to_dict()
        assert d["action"] is None
        assert d["direct_answer"] is None
        assert d["raw_response"] == "bad output"
        assert d["error"] == "parse failed"
        assert d["tool_error"] == ""

    def test_to_dict_tool_error_separate_from_agent_error(self):
        r = self._make_record(
            tool_success=False,
            tool_error="Repeated retrieve call rejected.",
            tool_metadata={"retrieve_guardrail": {"blocked": True}},
        )
        d = r.to_dict()
        assert d["error"] == ""
        assert d["tool_error"] == "Repeated retrieve call rejected."
        assert d["tool_metadata"] == {"retrieve_guardrail": {"blocked": True}}

    def test_to_dict_direct_answer(self):
        r = self._make_record(action=None, direct_answer="CO2", raw_response="CO2")
        d = r.to_dict()
        assert d["action"] is None
        assert d["direct_answer"] == "CO2"
        assert d["raw_response"] == "CO2"

    def test_raw_action_alias(self):
        r = self._make_record(raw_response='{"action":"lookup"}')
        assert r.raw_action == '{"action":"lookup"}'

    def test_to_dict_redacts_inline_image_data_urls(self):
        raw_request = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "look at this"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,abcdefghij"
                    },
                },
            ],
        }]
        r = self._make_record(raw_request=raw_request)

        d = r.to_dict()

        assert (
            d["raw_request"][0]["content"][1]["image_url"]["url"]
            == "data:image/jpeg;base64,<redacted:10 base64 chars>"
        )
        assert raw_request[0]["content"][1]["image_url"]["url"] == "data:image/jpeg;base64,abcdefghij"


# ──────────────────────────────────────────────────────────────────────────────
# EpisodeRecord
# ──────────────────────────────────────────────────────────────────────────────

class TestEpisodeRecord:
    def _make_episode(self, n_steps=2, reward=1.0):
        steps = [
            StepRecord(
                step=i,
                action=ActionCall(action="lookup", params={"keyword": str(i)}),
                observation={"goal": "q"},
                reward=reward / n_steps if i < n_steps - 1 else reward - reward / n_steps * (n_steps - 1),
                terminated=(i == n_steps - 1),
                truncated=False,
            )
            for i in range(n_steps)
        ]
        return EpisodeRecord(
            task_id="t-0",
            idx=0,
            steps=steps,
            total_reward=reward,
            terminated=True,
            truncated=False,
            chat=[],
            usage={"total_tokens": 42},
            cost={"total_cost_usd": 0.123},
        )

    def test_success_true_when_reward_positive(self):
        ep = self._make_episode(reward=1.0)
        assert ep.success is True

    def test_success_false_when_reward_zero(self):
        ep = self._make_episode(reward=0.0)
        assert ep.success is False

    def test_n_steps(self):
        ep = self._make_episode(n_steps=3)
        assert ep.n_steps == 3

    def test_to_dict_keys(self):
        ep = self._make_episode()
        d = ep.to_dict()
        for key in ("task_id", "idx", "reward", "terminated", "truncated", "steps",
                    "elapsed", "trajectory", "chat", "metadata"):
            assert key in d, f"missing key: {key}"
        assert "usage" not in d
        assert "cost" not in d

    def test_to_dict_can_include_usage_and_cost_when_requested(self):
        ep = self._make_episode()
        d = ep.to_dict(include_usage_cost=True)
        assert d["usage"] == {"total_tokens": 42}
        assert d["cost"] == {"total_cost_usd": 0.123}

    def test_to_dict_trajectory_length(self):
        ep = self._make_episode(n_steps=3)
        assert len(ep.to_dict()["trajectory"]) == 3

    def test_to_dict_redacts_inline_images_in_trajectory(self):
        step = StepRecord(
            step=0,
            action=None,
            observation={"goal": "q"},
            reward=1.0,
            terminated=True,
            truncated=False,
            raw_request=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,xyz"},
                    }
                ],
            }],
        )
        ep = EpisodeRecord(
            task_id="t-0",
            idx=0,
            steps=[step],
            total_reward=1.0,
            terminated=True,
            truncated=False,
            chat=[],
            usage={},
            cost={},
        )

        d = ep.to_dict()

        assert (
            d["trajectory"][0]["raw_request"][0]["content"][0]["image_url"]["url"]
            == "data:image/png;base64,<redacted:3 base64 chars>"
        )

    # Backward-compat dict access
    def test_compat_reward(self):
        ep = self._make_episode(reward=0.75)
        assert ep["reward"] == 0.75

    def test_compat_steps(self):
        ep = self._make_episode(n_steps=2)
        assert ep["steps"] == 2

    def test_compat_trajectory(self):
        ep = self._make_episode(n_steps=2)
        assert isinstance(ep["trajectory"], list)
        assert len(ep["trajectory"]) == 2

    def test_compat_task_id(self):
        ep = self._make_episode()
        assert ep["task_id"] == "t-0"

    def test_compat_get_default(self):
        ep = self._make_episode()
        assert ep.get("nonexistent_key", "fallback") == "fallback"

    def test_compat_contains(self):
        ep = self._make_episode()
        assert "reward" in ep
        assert "task_id" in ep
        assert "nonexistent" not in ep

    def test_compat_keyerror(self):
        ep = self._make_episode()
        with pytest.raises(KeyError):
            _ = ep["nonexistent_key"]

    def test_iter_yields_dict_keys(self):
        ep = self._make_episode()
        keys = list(ep)
        assert "reward" in keys
        assert "task_id" in keys


# ──────────────────────────────────────────────────────────────────────────────
# Integration: env observation_schema and reward_spec
# ──────────────────────────────────────────────────────────────────────────────

class TestEnvSchemaAttributes:
    def test_surgknow_env_has_observation_schema(self):
        import envs  # noqa: F401
        import surgagent
        env = surgagent.make("SurgAgentGym/SurgAgentGymEnv-v0")
        assert isinstance(env.observation_schema, ObservationSchema)
        env.close()

    def test_surgknow_env_has_reward_spec(self):
        import envs  # noqa: F401
        import surgagent
        env = surgagent.make("SurgAgentGym/SurgAgentGymEnv-v0")
        assert isinstance(env.reward_spec, RewardSpec)
        assert env.reward_spec.type == "binary"
        env.close()

    def test_obs_passes_schema_validation(self):
        import envs  # noqa: F401
        import surgagent
        env = surgagent.make("SurgAgentGym/SurgAgentGymEnv-v0")
        obs, _ = env.reset()
        result = env.observation_schema.validate(obs)
        # Should have no hard errors (warnings OK for domain fields)
        assert result.ok, f"Observation failed schema validation: {result}"
        env.close()
