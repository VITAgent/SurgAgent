#!/usr/bin/env python3
"""
CLI script: batch evaluation of an agent on a benchmark.

Usage
-----
::

    python scripts/run_batch.py \
        --benchmark SurgKnowBench \
        --agent openai \
        --model gpt-4o \
        --condition C0 \
        --visual-config V1 \
        --split test \
        --output results/run1.jsonl \
        --n-workers 1

Or via the installed entry-point::

    surgagent-batch --benchmark SurgKnowBench --agent openai --model gpt-4o
"""

import argparse
from collections import defaultdict
import importlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

# Make sure the project root is on sys.path when running as a script
sys.path.insert(0, str(Path(__file__).parent.parent))

import envs  # noqa: F401 – registers built-in environments

from configs import CONDITIONS
from surgagent.benchmark.base import BenchmarkConfig
from surgagent.runners.batch import BatchRunner
from surgagent.utils.logging import get_logger

logger = get_logger(__name__)

_USAGE_TOTAL_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cached_prompt_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)

_COST_TOTAL_KEYS = (
    "prompt_cost_usd",
    "completion_cost_usd",
    "total_cost_usd",
    "total_cost_without_cache_usd",
    "cache_savings_usd",
)


def _eval_output_paths(episodic_path: Path) -> tuple[Path, Path]:
    parts = episodic_path.parts
    if "results_debug" in parts:
        idx = parts.index("results_debug")
        eval_dir = Path("eval_results_debug").joinpath(*parts[idx + 1 : -1])
    elif "results" in parts:
        idx = parts.index("results")
        eval_dir = Path("eval_results").joinpath(*parts[idx + 1 : -1])
    else:
        eval_dir = Path("eval_results")
    eval_dir.mkdir(parents=True, exist_ok=True)
    return (
        eval_dir / f"{episodic_path.stem}_eval.json",
        eval_dir / f"{episodic_path.stem}_eval.csv",
    )


def _legacy_eval_output_paths(episodic_path: Path) -> tuple[Path, Path]:
    return (
        episodic_path.with_name(f"{episodic_path.stem}_eval.json"),
        episodic_path.with_name(f"{episodic_path.stem}_eval.csv"),
    )


def _relocate_eval_outputs(episodic_path: Path) -> tuple[Path, Path]:
    target_json, target_csv = _eval_output_paths(episodic_path)
    legacy_json, legacy_csv = _legacy_eval_output_paths(episodic_path)

    if legacy_json.exists() and legacy_json != target_json:
        target_json.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(legacy_json), str(target_json))
    if legacy_csv.exists() and legacy_csv != target_csv:
        target_csv.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(legacy_csv), str(target_csv))

    return target_json, target_csv



def _summarize_usage_by_dataset_task(results: list[Any]) -> dict[tuple[str, str], dict[str, float]]:
    summary: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for record in results:
        metadata = record.metadata if hasattr(record, "metadata") else record.get("metadata", {})
        usage = record.usage if hasattr(record, "usage") else record.get("usage", {})
        cost = getattr(record, "cost", None) if hasattr(record, "cost") else record.get("cost", {})
        if not isinstance(metadata, dict):
            metadata = {}
        if not isinstance(usage, dict):
            usage = {}
        if not isinstance(cost, dict):
            cost = {}
        key = (
            str(metadata.get("dataset") or metadata.get("procedure") or "unknown"),
            str(metadata.get("task") or "unknown"),
        )
        summary[key]["episodes"] += 1
        for usage_key in _USAGE_TOTAL_KEYS:
            summary[key][usage_key] += int(usage.get(usage_key, 0) or 0)
        for cost_key in _COST_TOTAL_KEYS:
            summary[key][cost_key] += float(cost.get(cost_key, 0.0) or 0.0)
    return summary


def _usage_output_path(episodic_path: Path) -> Path:
    return episodic_path.parent / "usage" / f"{episodic_path.stem}_usage.json"


def _overall_usage_totals(results: list[Any]) -> dict[str, float]:
    totals: dict[str, float] = {"episodes": len(results)}
    for usage_key in _USAGE_TOTAL_KEYS:
        totals[usage_key] = sum(int(r.usage.get(usage_key, 0) or 0) for r in results)
    for cost_key in _COST_TOTAL_KEYS:
        totals[cost_key] = round(
            sum(float(getattr(r, "cost", {}).get(cost_key, 0.0) or 0.0) for r in results),
            6,
        )
    return totals


def _load_usage_summary(episodic_path: Path) -> dict[str, Any] | None:
    usage_path = _usage_output_path(episodic_path)
    if not usage_path.exists():
        return None
    try:
        payload = json.loads(usage_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _merge_usage_payload(existing: dict[str, Any] | None, new_payload: dict[str, Any]) -> dict[str, Any]:
    if not existing:
        return new_payload

    merged = {
        "provider": new_payload.get("provider") or existing.get("provider"),
        "model": new_payload.get("model") or existing.get("model"),
        "episodic_jsonl": new_payload.get("episodic_jsonl") or existing.get("episodic_jsonl"),
        "overall": {},
        "by_dataset_task": {},
    }

    overall_keys = ("episodes", *_USAGE_TOTAL_KEYS, *_COST_TOTAL_KEYS)
    for key in overall_keys:
        old_value = existing.get("overall", {}).get(key, 0)
        new_value = new_payload.get("overall", {}).get(key, 0)
        if "cost" in key:
            merged["overall"][key] = round(float(old_value or 0.0) + float(new_value or 0.0), 6)
        else:
            merged["overall"][key] = int(old_value or 0) + int(new_value or 0)

    combined_keys = set(existing.get("by_dataset_task", {})) | set(new_payload.get("by_dataset_task", {}))
    for dataset_task in sorted(combined_keys):
        old_entry = existing.get("by_dataset_task", {}).get(dataset_task, {})
        new_entry = new_payload.get("by_dataset_task", {}).get(dataset_task, {})
        merged["by_dataset_task"][dataset_task] = {
            "episodes": int(old_entry.get("episodes", 0) or 0) + int(new_entry.get("episodes", 0) or 0),
        }
        for usage_key in _USAGE_TOTAL_KEYS:
            merged["by_dataset_task"][dataset_task][usage_key] = (
                int(old_entry.get(usage_key, 0) or 0) + int(new_entry.get(usage_key, 0) or 0)
            )
        for cost_key in _COST_TOTAL_KEYS:
            merged["by_dataset_task"][dataset_task][cost_key] = round(
                float(old_entry.get(cost_key, 0.0) or 0.0)
                + float(new_entry.get(cost_key, 0.0) or 0.0),
                6,
            )

    return merged


def _write_usage_summary(
    episodic_path: Path,
    agent_type: str,
    agent_config: dict[str, Any],
    results: list[Any],
) -> Path | None:
    if agent_type not in {"openai", "claude"}:
        return None

    usage_by_task = _summarize_usage_by_dataset_task(results)
    new_payload = {
        "provider": agent_type,
        "model": agent_config.get("model"),
        "episodic_jsonl": str(episodic_path),
        "overall": _overall_usage_totals(results),
        "by_dataset_task": {
            f"{dataset_name}/{task_name}": {
                "episodes": int(values.get("episodes", 0)),
                **{
                    usage_key: int(values.get(usage_key, 0))
                    for usage_key in _USAGE_TOTAL_KEYS
                },
                **{
                    cost_key: round(float(values.get(cost_key, 0.0)), 6)
                    for cost_key in _COST_TOTAL_KEYS
                },
            }
            for (dataset_name, task_name), values in sorted(usage_by_task.items())
        },
    }

    out = _usage_output_path(episodic_path)
    payload = _merge_usage_payload(_load_usage_summary(episodic_path), new_payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def _log_usage_summary(results: list[Any]) -> None:
    usage_by_task = _summarize_usage_by_dataset_task(results)
    if not usage_by_task:
        return
    overall = _overall_usage_totals(results)
    logger.info(
        "Usage totals: prompt=%d cached=%d completion=%d total=%d cost=$%.6f saved=$%.6f baseline_without_cache=$%.6f",
        int(overall.get("prompt_tokens", 0)),
        int(overall.get("cached_prompt_tokens", 0)),
        int(overall.get("completion_tokens", 0)),
        int(overall.get("total_tokens", 0)),
        float(overall.get("total_cost_usd", 0.0)),
        float(overall.get("cache_savings_usd", 0.0)),
        float(overall.get("total_cost_without_cache_usd", 0.0)),
    )
    logger.info("Usage summary by dataset/task:")
    for (dataset_name, task_name), values in sorted(usage_by_task.items()):
        logger.info(
            "  - %s / %s : episodes=%d prompt=%d cached=%d completion=%d total=%d cost=$%.6f saved=$%.6f",
            dataset_name,
            task_name,
            int(values.get("episodes", 0)),
            int(values.get("prompt_tokens", 0)),
            int(values.get("cached_prompt_tokens", 0)),
            int(values.get("completion_tokens", 0)),
            int(values.get("total_tokens", 0)),
            float(values.get("total_cost_usd", 0.0)),
            float(values.get("cache_savings_usd", 0.0)),
        )
# ──────────────────────────────────────────────────────────────────────────────
# Agent factory
# ──────────────────────────────────────────────────────────────────────────────

def _resolve_contract(agent_type: str, config: dict):
    """Map a config-level contract name to a concrete contract object.

    Keeping this mapping in the CLI path lets checked-in YAML files select
    stronger backend-native constrained decoding without duplicating agent
    construction logic across scripts.

    This helper is only for explicit config overrides. When no ``contract``
    key is provided, we intentionally return ``None`` and let the agent class
    pick its own backend default. That matters for OpenAI in particular:
    ``OpenAIAgent`` now defaults to OpenAI structured output even without a
    dedicated YAML config file.

    ``no_tool`` takes precedence over any configured tool-calling contract.
    In direct-answer mode there is no tool schema to constrain, so forcing a
    guided/structured action contract would make the request invalid.  The
    one exception is the explicitly no-tool-compatible ``qwen_grounding``
    contract (Qwen3-VL native grounding for tool_localization), which is
    itself a direct-answer contract and must survive the no-tool short-circuit.
    """
    contract_name = config.get("contract")

    # Qwen grounding contracts are no-tool / direct-answer contracts by
    # construction (single-turn JSON bbox output). Resolve them up front so
    # the ``no_tool=True`` short-circuit below doesn't strip them back to
    # the backend default (VLLMDirectAnswerContract), which would overwrite
    # the Mode-A prompt with the generic DirectAnswer one.
    #
    # ``qwen_grounding``      → Qwen3-VL (Thinking + Instruct), [0, 1000]
    # ``qwen25_grounding``    → Qwen2.5-VL, resized pixel coords (factor=28)
    # ``internvl_grounding``  → InternVL2.x / 3.x, ref/box [0, 1000]
    if contract_name == "qwen_grounding":
        if agent_type != "vllm":
            raise ValueError(
                f"Contract '{contract_name}' is only supported with agent 'vllm', "
                f"got '{agent_type}'."
            )
        from surgagent.agents import QwenGroundingContract  # noqa: PLC0415
        return QwenGroundingContract()
    if contract_name == "qwen25_grounding":
        if agent_type != "vllm":
            raise ValueError(
                f"Contract '{contract_name}' is only supported with agent 'vllm', "
                f"got '{agent_type}'."
            )
        from surgagent.agents import Qwen25VLGroundingContract  # noqa: PLC0415
        return Qwen25VLGroundingContract()
    if contract_name == "internvl_grounding":
        if agent_type != "vllm":
            raise ValueError(
                f"Contract '{contract_name}' is only supported with agent 'vllm', "
                f"got '{agent_type}'."
            )
        from surgagent.agents import InternVLGroundingContract  # noqa: PLC0415
        return InternVLGroundingContract()
    if contract_name == "claude_grounding":
        if agent_type != "claude":
            raise ValueError(
                f"Contract '{contract_name}' is only supported with agent 'claude', "
                f"got '{agent_type}'."
            )
        from surgagent.agents import AnthropicGroundingContract  # noqa: PLC0415
        return AnthropicGroundingContract()

    if config.get("no_tool"):
        return None

    if not contract_name:
        return None

    from surgagent.agents import (  # noqa: PLC0415
        AnthropicDirectAnswerContract,
        AnthropicStructuredContract,
        OpenAIStructuredContract,
        TextJSONContract,
        VLLMGuidedContract,
    )

    if agent_type == "claude":
        if contract_name == "anthropic_structured":
            return AnthropicStructuredContract()
        if contract_name == "anthropic_direct_answer":
            return AnthropicDirectAnswerContract()
        if contract_name == "text_json":
            return TextJSONContract()
        raise ValueError(
            f"Unknown contract '{contract_name}' for Claude. "
            "Choose from: anthropic_structured, anthropic_direct_answer, text_json."
        )

    if contract_name == "openai_structured":
        return OpenAIStructuredContract()
    if contract_name == "qwen_native":
        # Native <tool_call> tool calling. The vLLM server must run
        # --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3.
        if agent_type != "vllm":
            raise ValueError(
                f"Contract '{contract_name}' is only supported with agent 'vllm', "
                f"got '{agent_type}'."
            )
        from surgagent.agents import QwenNativeToolsContract  # noqa: PLC0415
        return QwenNativeToolsContract()
    if contract_name == "vllm_guided":
        return VLLMGuidedContract(
            backend=config.get("guided_decoding_backend"),
        )

    raise ValueError(
        f"Unknown contract '{contract_name}'. "
        "Choose from: openai_structured, vllm_guided, qwen_native, "
        "qwen_grounding, qwen25_grounding, internvl_grounding, claude_grounding."
    )


def _normalize_contract_label(agent_type: str, config: dict[str, Any]) -> None:
    """Keep saved config snapshots aligned with the effective backend contract."""
    # Preserve the explicit Qwen-grounding labels regardless of no_tool — they
    # are direct-answer contracts themselves, and downstream eval reads the
    # bbox_convention + smart_resize_factor stamped here to pick the right
    # normalisation path (pixel→[0,1] for 2.5-VL vs /1000 for Qwen3-VL).
    # qwen_native is in the list for the same reason: it declares the same
    # native-frame localization attributes (COORD_CONVENTION et al.), so its
    # bbox_2d submissions need the identical eval-time rewrite.
    _grounding_name = config.get("contract")
    _grounding_registry = {
        "qwen_grounding":     "QwenGroundingContract",
        "qwen25_grounding":   "Qwen25VLGroundingContract",
        "internvl_grounding": "InternVLGroundingContract",
        "claude_grounding":   "AnthropicGroundingContract",
        "qwen_native":        "QwenNativeToolsContract",
    }
    if _grounding_name in _grounding_registry:
        import surgagent.agents as _agents  # noqa: PLC0415
        contract_cls = getattr(_agents, _grounding_registry[_grounding_name])
        config["bbox_convention"] = contract_cls.COORD_CONVENTION
        config["bbox_smart_resize_factor"] = contract_cls.SMART_RESIZE_FACTOR
        if _grounding_name == "claude_grounding":
            # Claude grounding normalisation also depends on the max-long-edge
            # resize tier. Persist it alongside the other bbox metadata so
            # downstream eval can replay the same normalisation rule.
            _claude_max_long_edge = config.get("bbox_claude_max_long_edge")
            if _claude_max_long_edge is None:
                _claude_max_long_edge = getattr(contract_cls, "CLAUDE_MAX_LONG_EDGE", None)
            if _claude_max_long_edge is not None:
                config["bbox_claude_max_long_edge"] = _claude_max_long_edge
        return

    if config.get("no_tool"):
        if agent_type == "openai":
            config["contract"] = "openai_direct_answer"
        elif agent_type == "claude":
            config["contract"] = "anthropic_direct_answer"
        elif agent_type == "vllm":
            config["contract"] = "vllm_direct_answer"
        else:
            config["contract"] = "direct_answer"
        return

    if config.get("contract"):
        return
    if agent_type == "openai":
        config["contract"] = "openai_structured"
    elif agent_type == "claude":
        config["contract"] = "anthropic_structured"
    elif agent_type == "vllm":
        config["contract"] = "vllm_guided"


def build_agent(agent_type: str, config: dict):
    """Instantiate the requested agent backend from a normalized config dict.

    The caller is expected to resolve all config sources first
    (YAML + CLI overrides + defaults) so backend constructors receive one
    final, backend-ready mapping.
    """
    contract = _resolve_contract(agent_type, config)
    if agent_type == "openai":
        from surgagent.agents.openai_agent import OpenAIAgent
        return OpenAIAgent(config=config, contract=contract)
    elif agent_type == "claude":
        from surgagent.agents.claude_agent import ClaudeAgent
        return ClaudeAgent(config=config, contract=contract)
    elif agent_type == "vllm":
        from surgagent.agents.vllm_agent import VLLMAgent
        return VLLMAgent(config=config, contract=contract)
    elif agent_type == "hf":
        from surgagent.agents.hf_agent import HFAgent
        return HFAgent(config=config, contract=contract)
    else:
        raise ValueError(f"Unknown agent type '{agent_type}'. Choose: openai, claude, vllm, hf")


def load_agent_config(path: str | Path | None) -> dict[str, Any]:
    """Load an agent config YAML file into a plain dict.

    We keep this intentionally lightweight because agent configs are currently
    simple key-value mappings such as the checked-in examples under
    ``configs/agents/``. Returning a plain dict lets the CLI merge YAML values
    with ad-hoc command-line overrides without introducing a separate config
    class just for the script path.
    """
    if path is None:
        return {}
    try:
        import yaml  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("pyyaml is required: pip install pyyaml") from exc

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Agent config must be a mapping, got {type(raw).__name__}.")
    return dict(raw)


# ──────────────────────────────────────────────────────────────────────────────
# Benchmark factory
# ──────────────────────────────────────────────────────────────────────────────

def _instantiate_benchmark(benchmark_cls, config: BenchmarkConfig | None):
    if config is None:
        return benchmark_cls()
    try:
        return benchmark_cls(config=config)
    except TypeError:
        return benchmark_cls(config)


def build_benchmark(name: str, config: BenchmarkConfig | None = None):
    # Try built-in benchmarks first
    try:
        module = importlib.import_module("benchmarks")
        return _instantiate_benchmark(getattr(module, name), config)
    except AttributeError:
        pass
    # Fall back to dotted import path (e.g. "mypackage.benchmarks:MyBenchmark")
    if ":" in name:
        mod_path, cls_name = name.rsplit(":", 1)
        mod = importlib.import_module(mod_path)
        return _instantiate_benchmark(getattr(mod, cls_name), config)
    raise ValueError(f"Benchmark '{name}' not found.")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="SurgAgentGym batch evaluation")
    p.add_argument("--benchmark", required=True, help="Benchmark class name or import path")
    p.add_argument("--data-path", default="data", help="Dataset root path")
    p.add_argument("--dataset", default="", help="Dataset name owned by the benchmark")
    p.add_argument("--task", default="", help="Task name filter within the selected dataset")
    p.add_argument(
        "--media-mode",
        default="auto",
        choices=["auto", "image", "video", "both"],
        help="How Cholec80 tasks should expose visual inputs",
    )
    p.add_argument(
        "--agent-config",
        default=None,
        help=(
            "Optional YAML file with agent settings "
            "(e.g. configs/agents/vllm_llava.yaml)."
        ),
    )
    p.add_argument("--agent", default=None, choices=["openai", "claude", "vllm", "hf"], help="Agent backend")
    p.add_argument("--model", default=None, help="Model name / path")
    p.add_argument("--base-url", default=None, help="Custom API base URL (vLLM / OpenAI-compatible)")
    p.add_argument("--api-key", default=None, help="API key (default: from provider env var)")
    p.add_argument("--split", default="test", help="Dataset split to evaluate")
    p.add_argument(
        "--task-source",
        default="downsample",
        choices=["debug", "main", "downsample", "hard"],
        help="Which task JSONLs to load: main, *_debug, *_downsample, or *_hard",
    )
    p.add_argument("--output", default="results/output.jsonl", help="Output JSONL file path")
    p.add_argument("--n-workers", type=int, default=1, help="Parallel workers (requires joblib)")
    p.add_argument("--max-tasks", type=int, default=None, help="Optional cap on the number of loaded tasks")
    p.add_argument("--max-steps", type=int, default=None, help="Override max steps per episode")
    p.add_argument(
        "--condition",
        default="C1",
        choices=list(CONDITIONS),
        help=(
            "Condition profile. C0 = no-tool baseline (single-step direct answer); "
            "C1 = perceive tool only; C2/C4/C-Full = perceive + retrieve over the SurgWiki KB; "
            "C2-Open/C2-Budget1/C2-Budget3/C2-NoCase = retrieval ablations of C2; "
            "C3 = perceive + web_search (open web, no KB); "
            "C2R = retrieve + submit only (no perceive)."
        ),
    )
    p.add_argument(
        "--visual-config",
        default="V1",
        choices=["V0", "V1", "V2", "V3"],
        help="Visual backend configuration. V1 is the canonical baseline.",
    )
    p.add_argument(
        "--no-tool",
        action="store_true",
        help="Use the no-tool baseline environment and direct-answer agent mode",
    )
    p.add_argument(
        "--reasoning-mode",
        default=None,
        choices=["on", "off"],
        help="Whether to include reasoning in the active output contract",
    )
    p.add_argument(
        "--enable-cot-prompt",
        action="store_true",
        help=(
            "Prepend a 'Think step by step before deciding on an action.' "
            "preamble to the contract's system prompt. Useful for "
            "non-CoT-trained models (Qwen2.5-VL, InternVL2.5, "
            "Qwen3-VL-Instruct) that otherwise produce short, descriptive "
            "reasoning without thinking through the decision."
        ),
    )
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sampling seed forwarded to the model for reproducible multi-seed runs.",
    )
    p.add_argument(
        "--logprobs",
        action="store_true",
        help="Capture per-step token logprobs (tau2-uq shape) into the episodic JSONL.",
    )
    p.add_argument(
        "--top-logprobs",
        type=int,
        default=20,
        help="Top-k alternatives per token when --logprobs is set.",
    )
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on multimodal frames/images attached to one prompt",
    )
    p.add_argument(
        "--skip-eval",
        action="store_true",
        help="Run inference only and skip benchmark.evaluate / eval sidecar generation",
    )
    p.add_argument(
        "--task-id-whitelist-file",
        default=None,
        help="Path to a text file with one task_id per line; only matching tasks will be run",
    )
    p.add_argument(
        "--contract",
        default=None,
        help=(
            "Explicitly select a structured-output contract "
            "(e.g. 'qwen_grounding' for Qwen3-VL native bbox grounding on "
            "tool_localization). Overrides the agent's backend default."
        ),
    )
    return p.parse_args()


def main():
    args = parse_args()

    agent_config = load_agent_config(args.agent_config)
    agent_type = args.agent or agent_config.get("provider")
    if not agent_type:
        raise ValueError("Agent backend is required. Pass --agent or set 'provider' in --agent-config.")

    agent_config["provider"] = agent_type
    agent_config.setdefault("temperature", 0.0)
    agent_config.setdefault("max_tokens", 1024)
    agent_config.setdefault("reasoning_mode", "off")
    # C0 is now the no-tool baseline; treat --condition C0 as equivalent to
    # --no-tool so downstream routing (env selection, contract suppression)
    # stays consistent regardless of which flag the caller used.
    if args.condition == "C0":
        args.no_tool = True
    agent_config["no_tool"] = args.no_tool

    # Apply CLI overrides on top of YAML config (if provided)
    if args.model is not None:
        agent_config["model"] = args.model
    if args.temperature is not None:
        agent_config["temperature"] = args.temperature
    if args.seed is not None:
        agent_config["seed"] = args.seed
    if args.logprobs:
        agent_config["capture_logprobs"] = True
        agent_config["top_logprobs"] = args.top_logprobs
    if args.max_tokens is not None:
        agent_config["max_tokens"] = args.max_tokens
    if args.max_frames is not None:
        agent_config["max_frames"] = args.max_frames
    if args.base_url:
        agent_config["base_url"] = args.base_url
    if args.api_key:
        agent_config["api_key"] = args.api_key
    if args.reasoning_mode is not None:
        agent_config["reasoning_mode"] = args.reasoning_mode
    if args.enable_cot_prompt:
        agent_config["enable_cot_prompt"] = True
    if args.contract is not None:
        agent_config["contract"] = args.contract

    if not agent_config.get("model"):
        raise ValueError(
            f"Model is required for agent backend '{agent_type}'. "
            "Pass --model or set 'model' in --agent-config."
        )

    _normalize_contract_label(agent_type, agent_config)

    task_filter = {}
    if args.task:
        task_filter["task"] = args.task
    if args.media_mode != "auto":
        task_filter["media_mode"] = args.media_mode

    env_kwargs = {}
    if not args.no_tool:
        env_kwargs["condition"] = args.condition
        env_kwargs["visual_config"] = args.visual_config
        # Propagate the agent-side visual-window size into the env so
        # PerceiveTool can render a task-aware schema whose `frame` index
        # space aligns with what the VLM actually sees (issue #96).
        mf = agent_config.get("max_frames")
        if mf is not None:
            env_kwargs["max_frames"] = mf

    benchmark_config = BenchmarkConfig(
        data_path=Path(args.data_path),
        dataset=args.dataset,
        env_id=("SurgAgentGym/SurgAgentGymNoToolEnv-v0" if args.no_tool else ""),
        env_kwargs=env_kwargs,
        task_filter=task_filter,
        max_tasks=args.max_tasks,
        extra={"task_source": args.task_source},
    )

    benchmark = build_benchmark(args.benchmark, config=benchmark_config)
    env = benchmark.make_env()
    agent = build_agent(str(agent_type), agent_config)

    # Qwen grounding contract reads ``data_path`` at runtime to load the
    # Qwen-specific goal template (``templates/<task>_qwen.txt``) and the
    # shared labels file. Inject it here so the contract doesn't have to
    # re-derive it from every observation.
    contract_obj = getattr(agent, "_contract", None) or getattr(agent, "contract", None)
    if contract_obj is not None and hasattr(contract_obj, "set_data_root"):
        contract_obj.set_data_root(args.data_path)

    logger.info("Benchmark : %s", benchmark.name)
    logger.info("Agent     : %s / %s", agent_type, agent_config.get("model"))
    logger.info("Env       : %s", benchmark.config.env_id)
    logger.info("Mode      : %s", "no-tool" if args.no_tool else "tool-calling")
    logger.info("Contract  : %s", agent_config.get("contract", "<backend-default>"))
    logger.info("Reasoning : %s", agent_config.get("reasoning_mode", "off"))
    if not args.no_tool:
        logger.info("Condition : %s", args.condition)
        logger.info("Visual    : %s", args.visual_config)
    logger.info("Split     : %s", args.split)
    if args.dataset:
        logger.info("Dataset   : %s", args.dataset)
    if args.task:
        logger.info("Task      : %s", args.task)
        if args.task == "tool_localization":
            logger.info(
                "Localization contract details: contract=%s bbox_convention=%s smart_resize_factor=%s claude_max_long_edge=%s",
                agent_config.get("contract", "<backend-default>"),
                agent_config.get("bbox_convention"),
                agent_config.get("bbox_smart_resize_factor"),
                agent_config.get("bbox_claude_max_long_edge"),
            )

    tasks = benchmark.load_tasks(split=args.split)

    if args.task_id_whitelist_file:
        whitelist_path = Path(args.task_id_whitelist_file)
        with whitelist_path.open() as _wf:
            whitelist_ids = {line.strip() for line in _wf if line.strip()}
        before = len(tasks)
        tasks = [
            t for idx, t in enumerate(tasks)
            if str(BatchRunner._task_id_for(t, idx)) in whitelist_ids
        ]
        logger.info("Whitelist filter: %d → %d tasks (file: %s)", before, len(tasks), whitelist_path)

    logger.info("Tasks     : %d", len(tasks))
    output_path = Path(args.output)

    existing_records = BatchRunner._load_existing(output_path)
    if existing_records:
        by_dataset_task: dict[tuple[str, str], int] = defaultdict(int)
        for record in existing_records:
            md = record.metadata if isinstance(record.metadata, dict) else {}
            dataset_name = str(md.get("dataset") or md.get("procedure") or "unknown")
            task_name = str(md.get("task") or "unknown")
            by_dataset_task[(dataset_name, task_name)] += 1

        logger.info("Existing output: %s", output_path)
        logger.info("Completed in output: %d episode(s)", len(existing_records))
        logger.info("Completed breakdown:")
        for (dataset_name, task_name), count in sorted(by_dataset_task.items()):
            logger.info("  - %s / %s : %d", dataset_name, task_name, count)
    else:
        logger.info("Existing output: %s", output_path)
        logger.info("Completed in output: 0 episode(s)")

    existing_task_ids = {str(record.task_id) for record in existing_records}
    skipped_task_ids = [
        str(BatchRunner._task_id_for(task, idx))
        for idx, task in enumerate(tasks)
        if str(BatchRunner._task_id_for(task, idx)) in existing_task_ids
    ]
    current_completed = len(skipped_task_ids)
    logger.info(
        "Current target progress: %d/%d completed; %d remaining.",
        current_completed,
        len(tasks),
        len(tasks) - current_completed,
    )
    logger.info(
        "Will skip %d already-completed task(s) for this target.",
        current_completed,
    )
    if skipped_task_ids:
        preview_head = skipped_task_ids[:5]
        preview_tail = skipped_task_ids[-5:] if len(skipped_task_ids) > 5 else []
        logger.info("Skipped task_id preview:")
        for task_id in preview_head:
            logger.info("  - %s", task_id)
        if preview_tail:
            omitted = len(skipped_task_ids) - len(preview_head) - len(preview_tail)
            if omitted > 0:
                logger.info("  - ... %d more omitted ...", omitted)
            for task_id in preview_tail:
                logger.info("  - %s", task_id)

    runner = BatchRunner(
        env=env,
        agent=agent,
        max_steps=args.max_steps,
        n_workers=args.n_workers,
        verbose=True,
    )

    results = runner.run(tasks=tasks, output_path=output_path)
    new_result_count = max(0, len(tasks) - current_completed)
    new_results = results[-new_result_count:] if new_result_count > 0 else []
    usage_json = _write_usage_summary(output_path, str(agent_type), agent_config, new_results)
    if usage_json is not None:
        _log_usage_summary(new_results)
        logger.info("Usage JSON : %s", usage_json)

    summary = runner.summary(results)
    if args.skip_eval:
        print("\n" + "=" * 60)
        print("INFERENCE COMPLETE")
        print("=" * 60)
        for k, v in summary.items():
            if isinstance(v, float):
                print(f"  {k:<25} {v:.4f}")
            else:
                print(f"  {k:<25} {v}")
        print("=" * 60)
        print(f"\nDetailed results → {args.output}")
        if usage_json is not None:
            print(f"Usage JSON       → {usage_json}")
            usage_payload = _load_usage_summary(Path(args.output))
            if usage_payload:
                overall = usage_payload.get("overall", {})
                print(f"Actual cost      → ${float(overall.get('total_cost_usd', 0.0)):.6f}")
                print(f"Saved by cache   → ${float(overall.get('cache_savings_usd', 0.0)):.6f}")
        return

    effective_max_steps = runner.max_steps
    if effective_max_steps is None:
        effective_max_steps = getattr(env, "max_steps", None)
    benchmark_snapshot = benchmark.config.to_snapshot_dict(
        split=args.split,
        max_steps=effective_max_steps,
    )
    agent_snap, env_snap = runner.snapshot_run_configs()
    metrics = benchmark.evaluate(
        results,
        episodic_jsonl=args.output,
        benchmark_config=benchmark_snapshot,
        agent_config=agent_snap,
        env_config=env_snap,
    )

    eval_json, eval_csv = _relocate_eval_outputs(Path(args.output))

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    for k, v in {**summary, **metrics}.items():
        if isinstance(v, float):
            print(f"  {k:<25} {v:.4f}")
        else:
            print(f"  {k:<25} {v}")
    print("=" * 60)
    print(f"\nDetailed results → {args.output}")
    if usage_json is not None:
        print(f"Usage JSON       → {usage_json}")
        usage_payload = _load_usage_summary(Path(args.output))
        if usage_payload:
            overall = usage_payload.get("overall", {})
            print(f"Actual cost      → ${float(overall.get('total_cost_usd', 0.0)):.6f}")
            print(f"Saved by cache   → ${float(overall.get('cache_savings_usd', 0.0)):.6f}")
    print(f"Evaluation JSON   → {eval_json}")
    print(f"Evaluation CSV    → {eval_csv}")


if __name__ == "__main__":
    main()
