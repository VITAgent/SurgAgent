#!/usr/bin/env python3
"""
Turn-based OpenAI Batch runner for SurgAgentGym.

Unlike ``scripts/run_openai_batch.py`` which assumes one model response per
task, this script supports multi-step tool-calling episodes by iterating:

1. Build one Batch request for every currently active episode.
2. Submit/wait/fetch OpenAI Batch outputs.
3. Execute the parsed action locally in the environment.
4. Repeat until every episode terminates or truncates.

This keeps OpenAI Batch parallelism across tasks while preserving the normal
agentic episode semantics for C1/C2/... runs.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
import time
from pathlib import Path
from typing import Any

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import envs  # noqa: F401

from scripts.run_batch import (
    _log_usage_summary,
    _normalize_contract_label,
    _relocate_eval_outputs,
    _write_usage_summary,
    build_agent,
    build_benchmark,
    load_agent_config,
)
from scripts.run_openai_batch import (
    DEFAULT_MAX_REQUEST_BYTES,
    _artifact_suffix,
    _call_openai_with_retry,
    _download_file_text,
    _extract_message_content,
    _usage_from_batch_body,
)
from configs import CONDITIONS
from surgagent.agents.structured_output.base import LLMResponse, ParsedText
from surgagent.core.schema import (
    ActionCall,
    AgentStep,
    EpisodeRecord,
    StepRecord,
    ToolSchema,
    ValidationResult,
)
from surgagent.runners.batch import BatchRunner
from surgagent.benchmark.base import BenchmarkConfig
from surgagent.utils.chat import Chat
from surgagent.utils.logging import get_logger

logger = get_logger(__name__)


def _now_iso() -> str:
    from datetime import datetime, timezone  # noqa: PLC0415

    return datetime.now(timezone.utc).isoformat()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-turn OpenAI Batch runner for SurgAgentGym")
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
    p.add_argument("--agent-config", default=None, help="Optional OpenAI agent YAML config")
    p.add_argument("--model", default=None, help="OpenAI model name")
    p.add_argument("--api-key", default=None, help="OpenAI API key override")
    p.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL")
    p.add_argument("--split", default="test", help="Dataset split to evaluate")
    p.add_argument(
        "--task-source",
        default="downsample",
        choices=["debug", "main", "downsample", "hard"],
        help="Whether to load main task JSONLs, *_debug JSONLs, *_downsample JSONLs, or *_hard JSONLs",
    )
    p.add_argument("--output", required=True, help="Output episodic JSONL path")
    p.add_argument("--max-tasks", type=int, default=None, help="Optional cap on loaded tasks")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument(
        "--reasoning-mode",
        default=None,
        choices=["on", "off"],
        help="Whether to include reasoning in the active output contract",
    )
    p.add_argument(
        "--enable-cot-prompt",
        action="store_true",
        help="Prepend the 'Think step by step' CoT preamble to user prompts.",
    )
    p.add_argument(
        "--condition",
        default="C1",
        choices=list(CONDITIONS),
        help="Knowledge condition used for the run",
    )
    p.add_argument("--visual-config", default="V1", help="Visual config profile")
    p.add_argument("--no-tool", action="store_true", help="Use the matched no-tool environment")
    p.add_argument(
        "--completion-window",
        default="24h",
        choices=["24h"],
        help="OpenAI Batch completion window",
    )
    p.add_argument("--poll-interval", type=int, default=30, help="Polling interval in seconds")
    p.add_argument(
        "--max-request-bytes",
        type=int,
        default=DEFAULT_MAX_REQUEST_BYTES,
        help="Maximum UTF-8 size for each OpenAI Batch input JSONL shard.",
    )
    p.add_argument("--skip-eval", action="store_true", help="Skip benchmark.evaluate")
    return p.parse_args()


def _normalize_agent_config(args: argparse.Namespace) -> dict[str, Any]:
    agent_config = load_agent_config(args.agent_config)
    provider = agent_config.get("provider", "openai")
    if provider != "openai":
        raise ValueError("OpenAI Batch loop currently supports only provider=openai.")

    agent_config["provider"] = "openai"
    agent_config.setdefault("temperature", 0.0)
    agent_config.setdefault("max_tokens", 1024)
    agent_config.setdefault("reasoning_mode", "off")

    no_tool = bool(args.no_tool or args.condition == "C0")
    agent_config["no_tool"] = no_tool

    if args.model is not None:
        agent_config["model"] = args.model
    if args.api_key:
        agent_config["api_key"] = args.api_key
    if args.base_url:
        agent_config["base_url"] = args.base_url
    if args.temperature is not None:
        agent_config["temperature"] = args.temperature
    if args.max_tokens is not None:
        agent_config["max_tokens"] = args.max_tokens
    if args.max_frames is not None:
        agent_config["max_frames"] = args.max_frames
    if args.reasoning_mode is not None:
        agent_config["reasoning_mode"] = args.reasoning_mode
    if args.enable_cot_prompt:
        agent_config["enable_cot_prompt"] = True

    if not agent_config.get("model"):
        raise ValueError("Model is required. Pass --model or set it in --agent-config.")

    _normalize_contract_label("openai", agent_config)
    return agent_config


def _build_benchmark_config(args: argparse.Namespace, *, no_tool: bool) -> BenchmarkConfig:
    task_filter: dict[str, Any] = {}
    if args.task:
        task_filter["task"] = args.task
    if args.media_mode != "auto":
        task_filter["media_mode"] = args.media_mode

    env_kwargs: dict[str, Any] = {}
    if not no_tool:
        env_kwargs["condition"] = args.condition
        env_kwargs["visual_config"] = args.visual_config

    return BenchmarkConfig(
        data_path=Path(args.data_path),
        dataset=args.dataset,
        env_id=("SurgAgentGym/SurgAgentGymNoToolEnv-v0" if no_tool else ""),
        env_kwargs=env_kwargs,
        task_filter=task_filter,
        max_tasks=args.max_tasks,
        extra={"task_source": args.task_source},
    )


def _task_ids_for(tasks: list[Any]) -> list[str]:
    return [str(BatchRunner._task_id_for(task, idx)) for idx, task in enumerate(tasks)]


def _completed_current_task_ids(task_ids: list[str], existing_task_ids: set[str]) -> set[str]:
    return {task_id for task_id in task_ids if task_id in existing_task_ids}


def _is_complete_existing_record(record: EpisodeRecord) -> bool:
    return bool(record.terminated or record.truncated)


def _openai_client(agent_config: dict[str, Any]):
    from openai import OpenAI  # noqa: PLC0415

    kwargs: dict[str, Any] = {}
    if agent_config.get("api_key"):
        kwargs["api_key"] = agent_config["api_key"]
    if agent_config.get("base_url"):
        kwargs["base_url"] = agent_config["base_url"]
    return OpenAI(**kwargs)


def _artifact_root(output_path: Path) -> Path:
    # Override-able via BATCH_ARTIFACT_ROOT (e.g. point at $HPCVAULT to keep
    # round artifacts off Lustre /anvme which has been hitting ENOSPC). The
    # contract subdir (c2 / c2r / no_tool / ...) is mirrored into the new root
    # so different output dirs do not collide. Suffix preserves the original
    # ".batch_loop" leaf for backward-compatible tooling.
    override = os.environ.get("BATCH_ARTIFACT_ROOT")
    if override:
        return Path(override) / output_path.parent.name / ".batch_loop"
    return output_path.parent / ".batch_loop"


def _round_paths(
    output_path: Path,
    *,
    artifact_suffix: str,
    round_idx: int,
    shard_idx: int,
) -> dict[str, Path]:
    root = _artifact_root(output_path)
    stem = output_path.stem
    base = f"{stem}{artifact_suffix}_round-{round_idx:04d}_shard-{shard_idx:04d}"
    return {
        "root": root,
        "requests": root / f"{base}_requests.jsonl",
        "output_raw": root / f"{base}_output.jsonl",
        "error_raw": root / f"{base}_error.jsonl",
    }


def _empty_usage() -> dict[str, int]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_prompt_tokens": 0,
    }


def _empty_cost() -> dict[str, float]:
    return {
        "prompt_cost_usd": 0.0,
        "completion_cost_usd": 0.0,
        "total_cost_usd": 0.0,
        "total_cost_without_cache_usd": 0.0,
        "cache_savings_usd": 0.0,
    }


def _accumulate_counts(target: dict[str, Any], delta: dict[str, Any]) -> None:
    for key, value in (delta or {}).items():
        if isinstance(value, float):
            target[key] = round(float(target.get(key, 0.0)) + float(value or 0.0), 6)
        else:
            target[key] = int(target.get(key, 0) or 0) + int(value or 0)


def _snapshot_env_state(env, *, elapsed: float) -> dict[str, Any]:
    return {
        "step_count": int(getattr(env, "_step_count", 0)),
        "episode_elapsed": float(elapsed),
        "current_task": deepcopy(getattr(env, "_current_task", None)),
        "artifact_registry": deepcopy(getattr(env, "_artifact_registry", {})),
        "episode_artifacts": deepcopy(getattr(env, "_episode_artifacts", [])),
        "accumulated_media": deepcopy(getattr(env, "_accumulated_media", [])),
        "in_force_window": bool(getattr(env, "_in_force_window", False)),
        "chat_messages": deepcopy(getattr(env.chat, "full_messages", [])),
    }


def _restore_env_state(env, state: dict[str, Any]) -> None:
    env._step_count = int(state.get("step_count", 0))
    env._episode_start_time = time.time() - float(state.get("episode_elapsed", 0.0))
    env._current_task = deepcopy(state.get("current_task"))
    if hasattr(env, "_artifact_registry"):
        env._artifact_registry = deepcopy(state.get("artifact_registry", {}))
    if hasattr(env, "_episode_artifacts"):
        env._episode_artifacts = deepcopy(state.get("episode_artifacts", []))
    if hasattr(env, "_accumulated_media"):
        env._accumulated_media = deepcopy(state.get("accumulated_media", []))
    if hasattr(env, "_in_force_window"):
        env._in_force_window = bool(state.get("in_force_window", False))

    chat = Chat()
    for message in state.get("chat_messages", []) or []:
        if not isinstance(message, dict):
            continue
        chat.add_message(
            role=str(message.get("role", "user")),
            content=str(message.get("content", "")),
            metadata=message.get("metadata") if isinstance(message.get("metadata"), dict) else None,
        )
    env.chat = chat


def _serialize_step_record(record: StepRecord) -> dict[str, Any]:
    payload = record.to_dict(redact_inline_images=True)
    payload["observation"] = deepcopy(record.observation)
    return payload


def _deserialize_step_record(payload: dict[str, Any]) -> StepRecord:
    action_payload = payload.get("action")
    action = None
    if isinstance(action_payload, dict):
        action = ActionCall(
            action=str(action_payload.get("action", "")),
            params=dict(action_payload.get("params", {}) or {}),
            raw=payload.get("raw_response", "") or "",
        )
    validation = ValidationResult(
        errors=list(payload.get("validation_errors", []) or []),
        warnings=list(payload.get("validation_warnings", []) or []),
    )
    return StepRecord(
        step=int(payload.get("step", 0)),
        action=action,
        reasoning=payload.get("reasoning"),
        direct_answer=payload.get("direct_answer"),
        observation=deepcopy(payload.get("observation", {})),
        reward=float(payload.get("reward", 0.0) or 0.0),
        terminated=bool(payload.get("terminated", False)),
        truncated=bool(payload.get("truncated", False)),
        tool_success=bool(payload.get("tool_success", True)),
        validation=validation,
        elapsed=float(payload.get("elapsed", 0.0) or 0.0),
        raw_request=deepcopy(payload.get("raw_request", []) or []),
        raw_response=str(payload.get("raw_response", "") or ""),
        error=str(payload.get("error", "") or ""),
    )


def _build_request_for_episode(agent, episode: dict[str, Any]) -> dict[str, Any]:
    obs = deepcopy(episode["current_observation"])
    conversation = deepcopy(episode.get("conversation", []))

    agent.reset()
    agent._conversation = conversation
    agent._contract.set_runtime_context(obs)
    raw_tools = obs.get("available_tools", [])
    agent._tool_schemas = [
        ToolSchema.from_dict(item) if isinstance(item, dict) else item
        for item in raw_tools
    ]

    if not agent._conversation:
        system = agent._build_system_prompt(agent._tool_schemas)
        agent._conversation.append({"role": "system", "content": system})

    agent._conversation.append(agent._obs_to_messages(obs))
    body = {
        "model": agent.config.get("model", "gpt-4o"),
        "messages": deepcopy(agent._conversation),
        "temperature": agent.config.get("temperature", 0.0),
        "max_tokens": agent.config.get("max_tokens", 1024),
        **agent._prompt_cache_request_kwargs(),
        **agent._contract.request_kwargs(agent._tool_schemas),
    }
    return {
        "custom_id": str(episode["task_id"]),
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": body,
    }


def _complete_episode(episode: dict[str, Any], env, runner: BatchRunner) -> EpisodeRecord:
    steps = [_deserialize_step_record(item) for item in episode.get("step_records", [])]
    metadata: dict[str, Any] = {
        "agent_config": runner._snapshot_agent_config(),
        "env_config": runner._snapshot_env_config(),
    }
    if steps:
        metadata.update(runner._build_episodic_metadata(episode["task"], steps))
        last = steps[-1]
        if last.terminated:
            metadata["termination_task"] = "success"
        elif last.truncated:
            metadata["termination_task"] = "max_steps_exceeded"

    return EpisodeRecord(
        task_id=episode["task_id"],
        idx=int(episode["idx"]),
        steps=steps,
        total_reward=float(episode.get("total_reward", 0.0) or 0.0),
        terminated=bool(episode.get("terminated", False)),
        truncated=bool(episode.get("truncated", False)),
        chat=deepcopy(episode.get("chat_messages", []) or []),
        usage=dict(episode.get("usage", {}) or {}),
        cost=dict(episode.get("cost", {}) or {}),
        elapsed=float(episode.get("elapsed", 0.0) or 0.0),
        metadata=metadata,
    )


def _build_error_step(
    episode: dict[str, Any],
    *,
    request_messages: list[dict[str, Any]],
    raw_response: str,
    error_message: str,
) -> StepRecord:
    return StepRecord(
        step=int(episode["step_idx"]),
        action=None,
        reasoning=None,
        observation=deepcopy(episode["current_observation"]),
        reward=0.0,
        terminated=False,
        truncated=False,
        tool_success=False,
        validation=ValidationResult(),
        elapsed=float(episode.get("elapsed", 0.0) or 0.0),
        raw_request=deepcopy(request_messages),
        raw_response=raw_response,
        error=error_message,
    )


def _apply_batch_responses(
    *,
    agent,
    env,
    episodes: list[dict[str, Any]],
    request_map: dict[str, dict[str, Any]],
    response_map: dict[str, dict[str, Any]],
    error_map: dict[str, dict[str, Any]],
) -> None:
    for episode in episodes:
        request_line = request_map.get(str(episode["task_id"]))
        response_line = response_map.get(str(episode["task_id"]))
        error_line = error_map.get(str(episode["task_id"]))
        request_messages = list(((request_line or {}).get("body") or {}).get("messages", []))

        _restore_env_state(env, episode["env_state"])
        obs = deepcopy(episode["current_observation"])
        agent.reset()
        agent._contract.set_runtime_context(obs)

        if response_line is None:
            error_payload = error_line.get("error") if isinstance(error_line, dict) else None
            error_message = "Missing batch response."
            if isinstance(error_payload, dict):
                error_message = str(error_payload.get("message") or error_message)
            step = _build_error_step(
                episode,
                request_messages=request_messages,
                raw_response="",
                error_message=error_message,
            )
            episode["step_records"].append(_serialize_step_record(step))
            episode["elapsed"] = float(step.elapsed)
            episode["status"] = "completed"
            episode["truncated"] = True
            episode["chat_messages"] = deepcopy(env.chat.full_messages)
            continue

        body = ((response_line.get("response") or {}).get("body") or {})
        raw_content = _extract_message_content(body)
        usage = _usage_from_batch_body(body)
        online_cost = agent._estimate_cost(usage)
        cost = {
            key: (round(float(value) * 0.5, 6) if isinstance(value, (int, float)) else value)
            for key, value in online_cost.items()
        }
        _accumulate_counts(episode["usage"], usage)
        _accumulate_counts(episode["cost"], cost)

        parsed = agent._contract.parse(LLMResponse(content=raw_content, raw=body))

        if isinstance(parsed, ParsedText):
            next_obs, reward, terminated, truncated, info = env.step(parsed.text)
            step = StepRecord(
                step=int(episode["step_idx"]),
                action=None,
                reasoning=parsed.reasoning,
                direct_answer=parsed.text,
                observation=next_obs,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                tool_success=info.get("tool_success", True),
                validation=info.get("validation", ValidationResult()),
                elapsed=float(info.get("elapsed", episode.get("elapsed", 0.0)) or 0.0),
                raw_request=deepcopy(request_messages),
                raw_response=parsed.raw or raw_content,
                error="",
            )
        elif isinstance(parsed, AgentStep):
            next_obs, reward, terminated, truncated, info = env.step(
                parsed.action_call.action,
                **parsed.action_call.params,
            )
            step = StepRecord(
                step=int(episode["step_idx"]),
                action=parsed.action_call,
                reasoning=parsed.reasoning,
                observation=next_obs,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                tool_success=info.get("tool_success", True),
                validation=info.get("validation", ValidationResult()),
                elapsed=float(info.get("elapsed", episode.get("elapsed", 0.0)) or 0.0),
                raw_request=deepcopy(request_messages),
                raw_response=raw_content,
                error="",
            )
        else:
            step = _build_error_step(
                episode,
                request_messages=request_messages,
                raw_response=raw_content,
                error_message=getattr(parsed, "reason", "Failed to parse OpenAI Batch response."),
            )
            episode["step_records"].append(_serialize_step_record(step))
            episode["elapsed"] = float(step.elapsed)
            episode["conversation"] = deepcopy(request_messages)
            episode["conversation"].append({"role": "assistant", "content": raw_content})
            episode["status"] = "completed"
            episode["truncated"] = True
            episode["chat_messages"] = deepcopy(env.chat.full_messages)
            continue

        episode["step_records"].append(_serialize_step_record(step))
        episode["total_reward"] = round(float(episode.get("total_reward", 0.0)) + float(step.reward), 6)
        episode["elapsed"] = float(step.elapsed)
        episode["conversation"] = deepcopy(request_messages)
        episode["conversation"].append({"role": "assistant", "content": raw_content})
        episode["terminated"] = bool(step.terminated)
        episode["truncated"] = bool(step.truncated)
        episode["chat_messages"] = deepcopy(env.chat.full_messages)

        if step.terminated or step.truncated:
            episode["status"] = "completed"
        else:
            episode["current_observation"] = deepcopy(step.observation)
            episode["step_idx"] = int(episode["step_idx"]) + 1
            episode["env_state"] = _snapshot_env_state(env, elapsed=episode["elapsed"])


def _merge_records_into_output(output_path: Path, records: list[EpisodeRecord]) -> int:
    if not records:
        return 0

    existing_lines: list[str] = []
    if output_path.exists():
        with output_path.open(encoding="utf-8") as handle:
            existing_lines = [line.rstrip("\n") for line in handle if line.strip()]

    new_task_ids = {str(record.task_id) for record in records}
    kept_existing: list[str] = []
    for line in existing_lines:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(payload.get("task_id", "")) not in new_task_ids:
            kept_existing.append(line)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for line in kept_existing:
            handle.write(line + "\n")
        for record in records:
            handle.write(json.dumps(record.to_dict(redact_inline_images=True), default=str) + "\n")

    return len(kept_existing)


def _checkpoint_completed_episodes(
    *,
    output_path: Path,
    episodes: list[dict[str, Any]],
    env,
    runner: BatchRunner,
    round_idx: int,
    shard_idx: int,
) -> None:
    completed = [
        episode
        for episode in episodes
        if (
            episode.get("status") == "completed"
            and (episode.get("terminated") or episode.get("truncated"))
            and not episode.get("checkpointed")
        )
    ]
    if not completed:
        return

    records = [_complete_episode(episode, env, runner) for episode in completed]
    kept_existing = _merge_records_into_output(output_path, records)
    for episode in completed:
        episode["checkpointed"] = True
    logger.info(
        "Checkpointed round %d shard %d completed episode(s): %d | existing records kept: %d | output: %s",
        round_idx,
        shard_idx,
        len(records),
        kept_existing,
        output_path,
    )


def _run_round(
    *,
    client,
    agent,
    env,
    runner,
    output_path: Path,
    artifact_suffix: str,
    episodes: list[dict[str, Any]],
    completion_window: str,
    poll_interval: int,
    max_request_bytes: int,
    round_idx: int,
) -> None:
    active = [episode for episode in episodes if episode.get("status") == "active"]

    for shard_idx, shard in enumerate(_iter_request_shards(active, agent, max_request_bytes=max_request_bytes), start=1):
        paths = _round_paths(
            output_path,
            artifact_suffix=artifact_suffix,
            round_idx=round_idx,
            shard_idx=shard_idx,
        )
        paths["root"].mkdir(parents=True, exist_ok=True)
        paths["requests"].write_text(
            "\n".join(shard["request_lines"]) + ("\n" if shard["request_lines"] else ""),
            encoding="utf-8",
        )

        with paths["requests"].open("rb") as handle:
            file_obj = _call_openai_with_retry(
                f"OpenAI batch input upload (round {round_idx}, shard {shard_idx})",
                lambda: client.files.create(file=handle, purpose="batch"),
            )
        batch_obj = _call_openai_with_retry(
            f"OpenAI batch creation (round {round_idx}, shard {shard_idx})",
            lambda: client.batches.create(
                input_file_id=file_obj.id,
                endpoint="/v1/chat/completions",
                completion_window=completion_window,
                metadata={
                    "round_index": str(round_idx),
                    "shard_index": str(shard_idx),
                    "created_at": _now_iso(),
                },
            ),
        )

        logger.info(
            "Round %d shard %d submitted: batch=%s requests=%d bytes=%d",
            round_idx,
            shard_idx,
            batch_obj.id,
            len(shard["entries"]),
            int(shard.get("request_bytes", 0) or 0),
        )

        terminal = {"completed", "failed", "expired", "cancelled"}
        while True:
            batch_obj = client.batches.retrieve(batch_obj.id)
            status = getattr(batch_obj, "status", "unknown")
            logger.info("Round %d shard %d status: %s", round_idx, shard_idx, status)
            if status in terminal:
                break
            time.sleep(max(poll_interval, 1))

        output_text = _download_file_text(client, getattr(batch_obj, "output_file_id", None))
        error_text = _download_file_text(client, getattr(batch_obj, "error_file_id", None))
        if output_text:
            paths["output_raw"].write_text(output_text, encoding="utf-8")
        if error_text:
            paths["error_raw"].write_text(error_text, encoding="utf-8")

        response_map: dict[str, dict[str, Any]] = {}
        request_map: dict[str, dict[str, Any]] = {}
        error_map: dict[str, dict[str, Any]] = {}
        for line in shard["request_lines"]:
            if not line.strip():
                continue
            payload = json.loads(line)
            request_map[str(payload.get("custom_id"))] = payload
        for line in output_text.splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            response_map[str(payload.get("custom_id"))] = payload
        for line in error_text.splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            error_map[str(payload.get("custom_id"))] = payload

        _apply_batch_responses(
            agent=agent,
            env=env,
            episodes=list(shard["entries"]),
            request_map=request_map,
            response_map=response_map,
            error_map=error_map,
        )
        _checkpoint_completed_episodes(
            output_path=output_path,
            episodes=list(shard["entries"]),
            env=env,
            runner=runner,
            round_idx=round_idx,
            shard_idx=shard_idx,
        )


def _iter_request_shards(
    active: list[dict[str, Any]],
    agent,
    *,
    max_request_bytes: int,
):
    if max_request_bytes <= 0:
        raise ValueError("--max-request-bytes must be a positive integer.")

    shard_entries: list[dict[str, Any]] = []
    shard_lines: list[str] = []
    shard_bytes = 0

    for episode in active:
        request = _build_request_for_episode(agent, episode)
        line = json.dumps(request, ensure_ascii=False)
        line_bytes = len((line + "\n").encode("utf-8"))
        if line_bytes > max_request_bytes:
            raise ValueError(
                "Single OpenAI Batch request exceeds --max-request-bytes "
                f"({line_bytes} > {max_request_bytes}) for task_id={episode.get('task_id')}."
            )

        if shard_entries and shard_bytes + line_bytes > max_request_bytes:
            yield {
                "entries": shard_entries,
                "request_lines": shard_lines,
                "request_bytes": shard_bytes,
            }
            shard_entries = []
            shard_lines = []
            shard_bytes = 0

        shard_entries.append(episode)
        shard_lines.append(line)
        shard_bytes += line_bytes

    if shard_entries:
        yield {
            "entries": shard_entries,
            "request_lines": shard_lines,
            "request_bytes": shard_bytes,
        }


def main() -> None:
    args = _parse_args()
    agent_config = _normalize_agent_config(args)
    no_tool = bool(agent_config.get("no_tool"))
    benchmark_config = _build_benchmark_config(args, no_tool=no_tool)

    benchmark = build_benchmark(args.benchmark, config=benchmark_config)
    tasks = benchmark.load_tasks(split=args.split)
    output_path = Path(args.output)
    artifact_suffix = _artifact_suffix(
        dataset=args.dataset,
        task=args.task,
        split=args.split,
        task_source=args.task_source,
    )

    existing_records = BatchRunner._load_existing(output_path)
    existing_task_ids = {
        str(record.task_id)
        for record in existing_records
        if _is_complete_existing_record(record)
    }
    task_ids = _task_ids_for(tasks)
    completed_task_ids = _completed_current_task_ids(task_ids, existing_task_ids)
    logger.info(
        "Batch loop prepare summary — total tasks: %d | already done (skipped): %d | new requests: %d",
        len(tasks),
        len(completed_task_ids),
        len(tasks) - len(completed_task_ids),
    )
    if len(completed_task_ids) == len(tasks):
        logger.warning("All tasks already present in %s — nothing new to submit.", output_path)
        return

    env = benchmark.make_env()
    agent = build_agent("openai", dict(agent_config))
    runner = BatchRunner(env=env, agent=agent, verbose=False)

    episodes: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        task_id = task_ids[idx]
        if task_id in existing_task_ids:
            continue
        obs, _info = env.reset(options={"task": task})
        task_payload = task.to_dict() if hasattr(task, "to_dict") else dict(task)
        episodes.append(
            {
                "task_id": task_id,
                "idx": idx,
                "task": task_payload,
                "status": "active",
                "step_idx": 0,
                "conversation": [],
                "current_observation": deepcopy(obs),
                "env_state": _snapshot_env_state(env, elapsed=0.0),
                "step_records": [],
                "total_reward": 0.0,
                "terminated": False,
                "truncated": False,
                "usage": _empty_usage(),
                "cost": _empty_cost(),
                "elapsed": 0.0,
                "chat_messages": [],
            }
        )

    client = _openai_client(agent_config)
    round_idx = 0
    while any(episode.get("status") == "active" for episode in episodes):
        round_idx += 1
        logger.info(
            "Starting batch round %d with %d active episode(s).",
            round_idx,
            sum(1 for episode in episodes if episode.get("status") == "active"),
        )
        _run_round(
            client=client,
            agent=agent,
            env=env,
            runner=runner,
            output_path=output_path,
            artifact_suffix=artifact_suffix,
            episodes=episodes,
            completion_window=args.completion_window,
            poll_interval=args.poll_interval,
            max_request_bytes=args.max_request_bytes,
            round_idx=round_idx,
        )

    records = [_complete_episode(episode, env, runner) for episode in episodes]

    existing_lines: list[str] = []
    if output_path.exists():
        with output_path.open(encoding="utf-8") as handle:
            existing_lines = [line for line in handle if line.strip()]

    new_task_ids = {str(record.task_id) for record in records}
    kept_existing: list[str] = []
    for line in existing_lines:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(payload.get("task_id", "")) not in new_task_ids:
            kept_existing.append(line.rstrip("\n"))

    logger.info(
        "Merge summary — existing records kept: %d | new batch-loop records: %d | total: %d",
        len(kept_existing),
        len(records),
        len(kept_existing) + len(records),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for line in kept_existing:
            handle.write(line + "\n")
        for record in records:
            handle.write(json.dumps(record.to_dict(redact_inline_images=True), default=str) + "\n")

    usage_json = _write_usage_summary(output_path, "openai", agent_config, records)
    if usage_json is not None:
        _log_usage_summary(records)

    summary = runner.summary(records)
    print("\n" + "=" * 60)
    print("OPENAI BATCH LOOP COMPLETE")
    print("=" * 60)
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"  {key:<25} {value:.4f}")
        else:
            print(f"  {key:<25} {value}")
    print("=" * 60)
    print(f"\nDetailed results → {output_path}")
    if usage_json is not None:
        print(f"Usage JSON       → {usage_json}")

    if not args.skip_eval:
        effective_max_steps = getattr(env, "max_steps", None)
        metrics = benchmark.evaluate(
            records,
            episodic_jsonl=str(output_path),
            benchmark_config=benchmark_config.to_snapshot_dict(
                split=args.split,
                max_steps=effective_max_steps,
            ),
            agent_config=runner._snapshot_agent_config(),
            env_config=runner._snapshot_env_config(),
        )
        eval_json, eval_csv = _relocate_eval_outputs(output_path)
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key:<25} {value:.4f}")
            else:
                print(f"  {key:<25} {value}")
        print(f"Evaluation JSON  → {eval_json}")
        print(f"Evaluation CSV   → {eval_csv}")

    env.close()


if __name__ == "__main__":
    main()
