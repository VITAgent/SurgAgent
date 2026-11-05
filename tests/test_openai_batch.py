import argparse
from pathlib import Path

from scripts.run_openai_batch import (
    _artifact_paths,
    _artifact_suffix,
    _build_request_line,
    _extract_message_content,
    _prepare_or_load_state,
    _save_state,
    _usage_from_batch_body,
)
from surgagent.agents.openai_agent import OpenAIAgent
from scripts.run_openai_batch_loop import (
    _completed_current_task_ids,
    _is_complete_existing_record,
    _task_ids_for,
)
from surgagent.core.schema import EpisodeRecord


class _StubOpenAIAgent(OpenAIAgent):
    def _build_client(self):
        return object()


def test_build_request_line_uses_chat_completions_and_direct_answer_schema():
    agent = _StubOpenAIAgent(
        config={
            "provider": "openai",
            "model": "gpt-4o-mini",
            "no_tool": True,
            "temperature": 0.0,
            "max_tokens": 128,
            "prompt_caching": {"key": "batch-c0", "retention": "24h"},
        }
    )
    obs = {
        "goal": "What gas is used for pneumoperitoneum?",
        "available_tools": [],
        "step": 0,
    }

    request = _build_request_line(agent, "task-0-demo", obs)

    assert request["custom_id"] == "task-0-demo"
    assert request["method"] == "POST"
    assert request["url"] == "/v1/chat/completions"
    assert request["body"]["model"] == "gpt-4o-mini"
    assert request["body"]["messages"][0]["role"] == "system"
    assert request["body"]["messages"][1]["role"] == "user"
    assert request["body"]["prompt_cache_key"] == "batch-c0"
    assert request["body"]["prompt_cache_retention"] == "24h"
    assert request["body"]["response_format"]["type"] == "json_schema"
    assert request["body"]["response_format"]["json_schema"]["name"] == "direct_answer"


def test_build_request_line_uses_task_aware_label_list_schema():
    agent = _StubOpenAIAgent(
        config={
            "provider": "openai",
            "model": "gpt-4o-mini",
            "no_tool": True,
            "temperature": 0.0,
            "max_tokens": 128,
        }
    )
    obs = {
        "goal": "Identify all visible instruments.",
        "available_tools": [],
        "metadata": {"task": "tool_detection"},
        "step": 0,
    }

    request = _build_request_line(agent, "task-0-demo", obs)
    answer_schema = request["body"]["response_format"]["json_schema"]["schema"]["properties"]["answer"]

    assert answer_schema["type"] == "array"
    assert answer_schema["items"] == {"type": "string"}


def test_usage_from_batch_body_reads_cached_prompt_tokens():
    usage = _usage_from_batch_body({
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 60},
        }
    })

    assert usage == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cached_prompt_tokens": 60,
    }


def test_batch_loop_resume_counts_only_matching_task_ids():
    tasks = [
        {"id": "pitvis-tool_detection-test-video01-000024"},
        {"id": "pitvis-tool_detection-test-video01-000048"},
    ]
    existing = {
        "pitvis-phase_recognition-test-video01-000024",
        "pitvis-phase_recognition-test-video01-000048",
    }

    task_ids = _task_ids_for(tasks)

    assert _completed_current_task_ids(task_ids, existing) == set()


def test_batch_loop_resume_does_not_skip_missing_batch_response_records():
    record = EpisodeRecord(
        task_id="task-0",
        idx=0,
        steps=[],
        total_reward=0.0,
        terminated=False,
        truncated=False,
        chat=[],
        usage={},
    )

    assert not _is_complete_existing_record(record)


def test_extract_message_content_handles_string_and_block_payloads():
    assert _extract_message_content({
        "choices": [{"message": {"content": '{"answer": "CO2"}'}}]
    }) == '{"answer": "CO2"}'

    assert _extract_message_content({
        "choices": [{
            "message": {
                "content": [
                    {"type": "text", "text": '{"answer": "CO2"}'},
                ]
            }
        }]
    }) == '{"answer": "CO2"}'


def test_artifact_paths_use_hidden_batch_sidecar_directory():
    paths = _artifact_paths(Path("results_debug/v0/no_tool/demo.jsonl"))

    assert paths["root"] == Path("results_debug/v0/no_tool/.batch")


def test_artifact_paths_include_task_scoped_suffix():
    suffix = _artifact_suffix(
        dataset="heichole",
        task="calot_skill_assessment",
        split="test",
        task_source="downsample",
    )
    paths = _artifact_paths(Path("results/v0/no_tool/demo.jsonl"), suffix=suffix)

    assert paths["state"].name == "demo__heichole__calot-skill-assessment__test__downsample_batch_state.json"


def test_prepare_or_load_state_refreshes_when_existing_results_change(monkeypatch, tmp_path):
    output_path = tmp_path / "results.jsonl"
    state_path = tmp_path / ".batch" / "state.json"

    args = argparse.Namespace(
        output=str(output_path),
        state_file=str(state_path),
        dataset="heichole",
        task="calot_skill_assessment",
        split="test",
        task_source="downsample",
    )

    old_state = {
        "benchmark": "SurgKnowBench",
        "dataset": "heichole",
        "task": "calot_skill_assessment",
        "split": "test",
        "task_source": "downsample",
        "output_path": str(output_path),
        "entries": [{"task_id": "done-1"}],
        "batch_id": "batch_old",
    }
    _save_state(state_path, old_state)

    fresh_state = {
        "benchmark": "SurgKnowBench",
        "dataset": "heichole",
        "task": "calot_skill_assessment",
        "split": "test",
        "task_source": "downsample",
        "output_path": str(output_path),
        "entries": [],
    }

    monkeypatch.setattr("scripts.run_openai_batch._build_prepare_state", lambda _args: dict(fresh_state))

    resolved_path, state = _prepare_or_load_state(args)

    assert resolved_path == state_path
    assert state["entries"] == []
    assert state.get("batch_id") is None


def test_prepare_or_load_state_reuses_matching_pending_batch(monkeypatch, tmp_path):
    output_path = tmp_path / "results.jsonl"
    state_path = tmp_path / ".batch" / "state.json"

    args = argparse.Namespace(
        output=str(output_path),
        state_file=str(state_path),
        dataset="heichole",
        task="calot_skill_assessment",
        split="test",
        task_source="downsample",
    )

    existing_state = {
        "benchmark": "SurgKnowBench",
        "dataset": "heichole",
        "task": "calot_skill_assessment",
        "split": "test",
        "task_source": "downsample",
        "output_path": str(output_path),
        "entries": [{"task_id": "pending-1"}],
        "batch_id": "batch_old",
    }
    _save_state(state_path, existing_state)

    monkeypatch.setattr("scripts.run_openai_batch._build_prepare_state", lambda _args: {
        "benchmark": "SurgKnowBench",
        "dataset": "heichole",
        "task": "calot_skill_assessment",
        "split": "test",
        "task_source": "downsample",
        "output_path": str(output_path),
        "entries": [{"task_id": "pending-1"}],
    })

    resolved_path, state = _prepare_or_load_state(args)

    assert resolved_path == state_path
    assert state["batch_id"] == "batch_old"
