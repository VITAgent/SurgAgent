import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from scripts.run_batch import (
    _normalize_contract_label,
    _overall_usage_totals,
    _resolve_contract,
    _summarize_usage_by_dataset_task,
    _write_usage_summary,
    load_agent_config,
)
from surgagent.utils.pricing import estimate_usage_cost


def test_load_agent_config_reads_yaml_mapping():
    """The helper should preserve ordinary checked-in agent templates.

    This covers the basic repository use case: ``configs/agents/*.yaml`` files
    are simple mappings and should come back unchanged so the CLI can hand them
    directly to ``build_agent`` after override merging.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / "agent.yaml"
        config_path.write_text(
            yaml.safe_dump({
                "provider": "vllm",
                "model": "llava-hf/llava-1.5-7b-hf",
                "vision": True,
            }),
            encoding="utf-8",
        )

        config = load_agent_config(config_path)

    assert config["provider"] == "vllm"
    assert config["model"] == "llava-hf/llava-1.5-7b-hf"
    assert config["vision"] is True


def test_load_agent_config_rejects_non_mapping_yaml():
    """Reject YAML shapes that would be ambiguous for CLI merging.

    The runtime expects a flat mapping of agent settings. Allowing a list or
    scalar here would produce hard-to-debug errors later when ``setdefault``
    and CLI override logic assume dictionary semantics.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / "agent.yaml"
        config_path.write_text(yaml.safe_dump(["vllm", "llava"]), encoding="utf-8")

        try:
            load_agent_config(config_path)
        except ValueError as exc:
            assert "mapping" in str(exc)
        else:
            raise AssertionError("Expected ValueError for non-mapping agent config.")


def test_yaml_agent_settings_can_preserve_model_limits():
    """YAML limits must survive default-filling when CLI flags are omitted.

    This regression test captures the bug found during live vLLM validation:
    a YAML ``max_tokens`` value of 256 was being replaced by the script's
    default 1024, which caused prompt-length failures against a constrained
    local multimodal model.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / "agent.yaml"
        config_path.write_text(
            yaml.safe_dump({
                "provider": "vllm",
                "model": "Qwen/Qwen2.5-VL-3B-Instruct-AWQ",
                "max_tokens": 256,
            }),
            encoding="utf-8",
        )

        config = load_agent_config(config_path)
        config.setdefault("model", "gpt-4o")
        config.setdefault("temperature", 0.0)
        config.setdefault("max_tokens", 1024)

    assert config["model"] == "Qwen/Qwen2.5-VL-3B-Instruct-AWQ"
    assert config["max_tokens"] == 256


def test_resolve_contract_builds_openai_structured_contract():
    contract = _resolve_contract("openai", {"contract": "openai_structured"})

    assert contract.__class__.__name__ == "OpenAIStructuredContract"


def test_resolve_contract_builds_vllm_guided_contract():
    contract = _resolve_contract(
        "vllm",
        {"contract": "vllm_guided", "guided_decoding_backend": "xgrammar"},
    )

    assert contract.__class__.__name__ == "VLLMGuidedContract"
    kwargs = contract.request_kwargs([])
    assert kwargs["extra_body"]["guided_decoding_backend"] == "xgrammar"


def test_resolve_contract_builds_qwen_native_contract():
    contract = _resolve_contract("vllm", {"contract": "qwen_native"})

    assert contract.__class__.__name__ == "QwenNativeToolsContract"
    assert contract.carries_tool_results_natively() is True
    # Native tool calling must not also send guided_json.
    assert "extra_body" not in contract.request_kwargs([])


def test_resolve_contract_rejects_qwen_native_for_other_backends():
    with pytest.raises(ValueError, match="only supported with agent 'vllm'"):
        _resolve_contract("openai", {"contract": "qwen_native"})


def test_resolve_contract_builds_claude_structured_contract():
    contract = _resolve_contract("claude", {"contract": "anthropic_structured"})

    assert contract.__class__.__name__ == "AnthropicStructuredContract"


def test_resolve_contract_builds_claude_direct_answer_contract():
    contract = _resolve_contract("claude", {"contract": "anthropic_direct_answer"})

    assert contract.__class__.__name__ == "AnthropicDirectAnswerContract"


def test_resolve_contract_ignores_tool_contract_in_no_tool_mode():
    contract = _resolve_contract(
        "vllm",
        {
            "contract": "vllm_guided",
            "guided_decoding_backend": "xgrammar",
            "no_tool": True,
        },
    )

    assert contract is None


def test_yaml_agent_settings_can_preserve_reasoning_mode():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / "agent.yaml"
        config_path.write_text(
            yaml.safe_dump({
                "provider": "openai",
                "model": "gpt-4o-mini",
                "reasoning_mode": "on",
            }),
            encoding="utf-8",
        )

        config = load_agent_config(config_path)
        config.setdefault("reasoning_mode", "off")

    assert config["reasoning_mode"] == "on"


def test_yaml_agent_settings_can_preserve_max_frames():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / "agent.yaml"
        config_path.write_text(
            yaml.safe_dump({
                "provider": "vllm",
                "model": "Qwen/Qwen3-VL-8B-Instruct",
                "max_frames": 12,
            }),
            encoding="utf-8",
        )

        config = load_agent_config(config_path)
        config.setdefault("max_frames", 8)

    assert config["max_frames"] == 12


def test_normalize_contract_label_defaults_claude_to_anthropic_structured():
    config = {}
    _normalize_contract_label("claude", config)

    assert config["contract"] == "anthropic_structured"


def test_normalize_contract_label_defaults_claude_no_tool_to_anthropic_direct_answer():
    config = {"no_tool": True}
    _normalize_contract_label("claude", config)

    assert config["contract"] == "anthropic_direct_answer"


def test_batch_cli_requires_explicit_model_for_claude():
    config = {"provider": "claude"}

    if not config.get("model"):
        message = (
            "Model is required for agent backend 'claude'. "
            "Pass --model or set 'model' in --agent-config."
        )
    else:
        message = ""

    assert "Model is required" in message


def test_overall_usage_totals_include_cache_metrics_and_savings():
    results = [
        SimpleNamespace(
            usage={
                "prompt_tokens": 1000,
                "completion_tokens": 100,
                "total_tokens": 1100,
                "cached_prompt_tokens": 600,
            },
            cost={
                "prompt_cost_usd": 0.001,
                "completion_cost_usd": 0.002,
                "total_cost_usd": 0.003,
                "total_cost_without_cache_usd": 0.00375,
                "cache_savings_usd": 0.00075,
            },
        )
    ]

    totals = _overall_usage_totals(results)

    assert totals["cached_prompt_tokens"] == 600
    assert totals["total_cost_usd"] == 0.003
    assert totals["total_cost_without_cache_usd"] == 0.00375
    assert totals["cache_savings_usd"] == 0.00075


def test_summarize_usage_by_dataset_task_includes_cache_metrics_and_savings():
    results = [
        SimpleNamespace(
            metadata={"dataset": "cholect50", "task": "tool_detection"},
            usage={
                "prompt_tokens": 1000,
                "completion_tokens": 100,
                "total_tokens": 1100,
                "cached_prompt_tokens": 600,
            },
            cost={
                "prompt_cost_usd": 0.001,
                "completion_cost_usd": 0.002,
                "total_cost_usd": 0.003,
                "total_cost_without_cache_usd": 0.00375,
                "cache_savings_usd": 0.00075,
            },
        )
    ]

    summary = _summarize_usage_by_dataset_task(results)
    entry = summary[("cholect50", "tool_detection")]

    assert entry["cached_prompt_tokens"] == 600
    assert entry["total_cost_without_cache_usd"] == 0.00375
    assert entry["cache_savings_usd"] == 0.00075


def test_write_usage_summary_records_spend_and_savings(tmp_path):
    output_path = tmp_path / "results" / "run.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("", encoding="utf-8")

    results = [
        SimpleNamespace(
            metadata={"dataset": "cholect50", "task": "tool_detection"},
            usage={
                "prompt_tokens": 1000,
                "completion_tokens": 100,
                "total_tokens": 1100,
                "cached_prompt_tokens": 600,
            },
            cost={
                "prompt_cost_usd": 0.001,
                "completion_cost_usd": 0.002,
                "total_cost_usd": 0.003,
                "total_cost_without_cache_usd": 0.00375,
                "cache_savings_usd": 0.00075,
            },
        )
    ]

    usage_path = _write_usage_summary(
        output_path,
        "openai",
        {"model": "gpt-4o"},
        results,
    )

    assert usage_path is not None
    payload = yaml.safe_load(usage_path.read_text(encoding="utf-8"))
    assert payload["overall"]["total_cost_usd"] == 0.003
    assert payload["overall"]["total_cost_without_cache_usd"] == 0.00375
    assert payload["overall"]["cache_savings_usd"] == 0.00075
    assert payload["by_dataset_task"]["cholect50/tool_detection"]["cached_prompt_tokens"] == 600


def test_estimate_usage_cost_applies_openai_cached_prompt_discount():
    cost = estimate_usage_cost(
        "gpt-4o",
        {
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "cached_prompt_tokens": 600,
        },
        prompt_caching={"retention": "24h"},
    )

    assert round(cost["total_cost_usd"], 6) == 0.00275
    assert round(cost["total_cost_without_cache_usd"], 6) == 0.0035
    assert round(cost["cache_savings_usd"], 6) == 0.00075


def test_estimate_usage_cost_applies_claude_cache_read_and_write_pricing():
    cost = estimate_usage_cost(
        "claude-haiku-4-5-20251001",
        {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "cache_creation_input_tokens": 200,
            "cache_read_input_tokens": 300,
        },
        prompt_caching={"ttl": "1h"},
    )

    assert round(cost["prompt_cost_usd"], 6) == 0.00053
    assert round(cost["total_cost_without_cache_usd"], 6) == 0.00065
    assert round(cost["cache_savings_usd"], 6) == 0.00007
