#!/usr/bin/env python3
"""
OpenAI Batch API integration for SurgAgentGym no-tool runs.

This script reuses the existing benchmark/task loading path and OpenAI
direct-answer prompt construction, but submits requests through OpenAI's
asynchronous Batch API instead of sending them one-by-one online.

Current scope
-------------
- OpenAI backend only
- C0 / no-tool only
- Chat Completions carrier only
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import time
from pathlib import Path
from typing import Any, Callable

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
from surgagent.agents.structured_output.base import LLMResponse, ParsedText
from surgagent.benchmark.base import BenchmarkConfig
from surgagent.core.schema import EpisodeRecord, StepRecord, ValidationResult, _redact_inline_images
from surgagent.runners.batch import BatchRunner
from surgagent.utils.logging import get_logger

logger = get_logger(__name__)
DEFAULT_MAX_REQUEST_BYTES = 190 * 1024 * 1024


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify_part(value: str) -> str:
    text = "".join(ch if ch.isalnum() else "-" for ch in str(value).strip().lower())
    text = "-".join(part for part in text.split("-") if part)
    return text or "all"


def _artifact_suffix(*, dataset: str, task: str, split: str, task_source: str) -> str:
    parts = [
        _slugify_part(dataset or "all-datasets"),
        _slugify_part(task or "all-tasks"),
        _slugify_part(split or "split"),
        _slugify_part(task_source or "source"),
    ]
    return "__" + "__".join(parts)


def _artifact_paths(output_path: Path, suffix: str = "") -> dict[str, Path]:
    stem = output_path.stem
    root = output_path.parent / ".batch"
    return {
        "root": root,
        "requests": root / f"{stem}{suffix}_requests.jsonl",
        "state": root / f"{stem}{suffix}_batch_state.json",
        "output_raw": root / f"{stem}{suffix}_batch_output.jsonl",
        "error_raw": root / f"{stem}{suffix}_batch_error.jsonl",
    }


def _split_request_shards(
    entries: list[dict[str, Any]],
    request_lines: list[str],
    *,
    max_request_bytes: int,
) -> list[dict[str, Any]]:
    if max_request_bytes <= 0:
        raise ValueError("--max-request-bytes must be a positive integer.")
    if len(entries) != len(request_lines):
        raise ValueError("entries and request_lines must have the same length.")

    shards: list[dict[str, Any]] = []
    shard_entries: list[dict[str, Any]] = []
    shard_lines: list[str] = []
    shard_bytes = 0

    for entry, line in zip(entries, request_lines):
        line_bytes = len((line + "\n").encode("utf-8"))
        if line_bytes > max_request_bytes:
            raise ValueError(
                "Single OpenAI Batch request exceeds --max-request-bytes "
                f"({line_bytes} > {max_request_bytes}) for task_id={entry.get('task_id')}."
            )

        if shard_entries and shard_bytes + line_bytes > max_request_bytes:
            shards.append(
                {
                    "entries": shard_entries,
                    "request_lines": shard_lines,
                    "request_bytes": shard_bytes,
                }
            )
            shard_entries = []
            shard_lines = []
            shard_bytes = 0

        shard_entries.append(entry)
        shard_lines.append(line)
        shard_bytes += line_bytes

    if shard_entries:
        shards.append(
            {
                "entries": shard_entries,
                "request_lines": shard_lines,
                "request_bytes": shard_bytes,
            }
        )

    return shards


def _state_shards(state: dict[str, Any]) -> list[dict[str, Any]]:
    shards = state.get("shards")
    if isinstance(shards, list) and shards:
        return shards
    return [
        {
            "index": 1,
            "entries": state.get("entries", []),
            "requests_path": state.get("requests_path"),
            "output_raw_path": state.get("output_raw_path"),
            "error_raw_path": state.get("error_raw_path"),
            "input_file_id": state.get("input_file_id"),
            "batch_id": state.get("batch_id"),
            "batch": state.get("batch"),
        }
    ]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SurgAgentGym OpenAI Batch API runner")
    sub = p.add_subparsers(dest="action", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--benchmark", required=True, help="Benchmark class name or import path")
        sp.add_argument("--data-path", default="data", help="Dataset root path")
        sp.add_argument("--dataset", default="", help="Dataset name owned by the benchmark")
        sp.add_argument("--task", default="", help="Task name filter within the selected dataset")
        sp.add_argument(
            "--media-mode",
            default="auto",
            choices=["auto", "image", "video", "both"],
            help="How Cholec80 tasks should expose visual inputs",
        )
        sp.add_argument("--agent-config", default=None, help="Optional OpenAI agent YAML config")
        sp.add_argument("--model", default=None, help="OpenAI model name")
        sp.add_argument("--api-key", default=None, help="OpenAI API key override")
        sp.add_argument("--split", default="test", help="Dataset split to evaluate")
        sp.add_argument(
            "--task-source",
            default="downsample",
            choices=["debug", "main", "downsample"],
            help="Whether to load main task JSONLs, *_debug JSONLs, or *_downsample JSONLs",
        )
        sp.add_argument("--output", required=True, help="Output episodic JSONL path")
        sp.add_argument("--max-tasks", type=int, default=None, help="Optional cap on loaded tasks")
        sp.add_argument("--temperature", type=float, default=None)
        sp.add_argument("--max-tokens", type=int, default=None)
        sp.add_argument("--max-frames", type=int, default=None)
        sp.add_argument(
            "--max-request-bytes",
            type=int,
            default=DEFAULT_MAX_REQUEST_BYTES,
            help="Maximum UTF-8 size for each OpenAI Batch input JSONL shard.",
        )
        sp.add_argument(
            "--reasoning-mode",
            default=None,
            choices=["on", "off"],
            help="Whether to include reasoning in the active output contract",
        )

    def add_state_option(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--state-file",
            default=None,
            help="Optional path to the saved batch state JSON; defaults next to --output",
        )

    prepare = sub.add_parser("prepare", help="Build OpenAI Batch request JSONL for C0/no-tool tasks")
    add_common(prepare)

    submit = sub.add_parser("submit", help="Upload requests and create an OpenAI Batch job")
    add_common(submit)
    add_state_option(submit)
    submit.add_argument(
        "--completion-window",
        default="24h",
        choices=["24h"],
        help="OpenAI Batch completion window",
    )
    submit.add_argument("--wait", action="store_true", help="Poll until the batch reaches a terminal state")
    submit.add_argument("--poll-interval", type=int, default=30, help="Polling interval in seconds")

    status = sub.add_parser("status", help="Check the status of an existing OpenAI Batch job")
    add_state_option(status)
    status.add_argument("--batch-id", default=None, help="Batch id override")

    fetch = sub.add_parser("fetch", help="Download OpenAI Batch outputs and convert them to episodic JSONL")
    add_common(fetch)
    add_state_option(fetch)
    fetch.add_argument("--batch-id", default=None, help="Batch id override")
    fetch.add_argument("--skip-eval", action="store_true", help="Skip benchmark.evaluate")

    return p.parse_args()


def _normalize_openai_batch_config(args: argparse.Namespace) -> dict[str, Any]:
    agent_config = load_agent_config(getattr(args, "agent_config", None))
    provider = agent_config.get("provider", "openai")
    if provider != "openai":
        raise ValueError("OpenAI Batch integration currently supports only provider=openai.")

    agent_config["provider"] = "openai"
    agent_config.setdefault("temperature", 0.0)
    agent_config.setdefault("max_tokens", 1024)
    agent_config.setdefault("reasoning_mode", "off")
    agent_config["no_tool"] = True

    if args.model is not None:
        agent_config["model"] = args.model
    if args.api_key:
        agent_config["api_key"] = args.api_key
    if args.temperature is not None:
        agent_config["temperature"] = args.temperature
    if args.max_tokens is not None:
        agent_config["max_tokens"] = args.max_tokens
    if args.max_frames is not None:
        agent_config["max_frames"] = args.max_frames
    if args.reasoning_mode is not None:
        agent_config["reasoning_mode"] = args.reasoning_mode

    if not agent_config.get("model"):
        raise ValueError("Model is required. Pass --model or set it in --agent-config.")

    _normalize_contract_label("openai", agent_config)
    if agent_config.get("contract") != "openai_direct_answer":
        raise ValueError(
            "OpenAI Batch integration currently supports only C0/no-tool direct-answer runs."
        )

    return agent_config


def _build_benchmark_config(args: argparse.Namespace) -> BenchmarkConfig:
    task_filter: dict[str, Any] = {}
    if getattr(args, "task", ""):
        task_filter["task"] = args.task
    if getattr(args, "media_mode", "auto") != "auto":
        task_filter["media_mode"] = args.media_mode

    return BenchmarkConfig(
        data_path=Path(args.data_path),
        dataset=args.dataset,
        env_id="SurgAgentGym/SurgAgentGymNoToolEnv-v0",
        env_kwargs={},
        task_filter=task_filter,
        max_tasks=args.max_tasks,
        extra={"task_source": args.task_source},
    )


def _build_request_line(agent, custom_id: str, obs: dict[str, Any]) -> dict[str, Any]:
    agent._contract.set_runtime_context(obs)
    messages = [
        {"role": "system", "content": agent._build_system_prompt([])},
        agent._obs_to_messages(obs),
    ]
    body = {
        "model": agent.config.get("model", "gpt-4o"),
        "messages": messages,
        "temperature": agent.config.get("temperature", 0.0),
        "max_tokens": agent.config.get("max_tokens", 1024),
        **agent._prompt_cache_request_kwargs(),
        **agent._contract.request_kwargs([]),
    }
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": body,
    }


def _load_existing_task_ids(output_path: Path) -> set[str]:
    existing: set[str] = set()
    if not output_path.exists():
        return existing
    with output_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                tid = record.get("task_id")
                if tid:
                    existing.add(str(tid))
            except json.JSONDecodeError:
                pass
    return existing


def _build_prepare_state(args: argparse.Namespace) -> dict[str, Any]:
    output_path = Path(args.output)
    suffix = _artifact_suffix(
        dataset=args.dataset,
        task=args.task,
        split=args.split,
        task_source=args.task_source,
    )
    paths = _artifact_paths(output_path, suffix=suffix)
    agent_config = _normalize_openai_batch_config(args)
    benchmark_config = _build_benchmark_config(args)
    benchmark = build_benchmark(args.benchmark, config=benchmark_config)
    env = benchmark.make_env()
    agent = build_agent("openai", agent_config)
    tasks = benchmark.load_tasks(split=args.split)
    runner = BatchRunner(env=env, agent=agent, verbose=False)

    existing_task_ids = _load_existing_task_ids(output_path)
    if existing_task_ids:
        logger.info(
            "Existing results detected in %s — %d task(s) already done.",
            output_path,
            len(existing_task_ids),
        )

    entries: list[dict[str, Any]] = []
    request_lines: list[str] = []
    skipped = 0
    for idx, task in enumerate(tasks):
        task_id = str(BatchRunner._task_id_for(task, idx))
        if task_id in existing_task_ids:
            skipped += 1
            continue
        obs, _info = env.reset(options={"task": task})
        custom_id = f"task-{idx}-{task_id}"
        request = _build_request_line(agent, custom_id, obs)
        request_lines.append(json.dumps(request, ensure_ascii=False))
        entries.append({
            "custom_id": custom_id,
            "idx": idx,
            "task_id": task_id,
            "task": task.to_dict() if hasattr(task, "to_dict") else dict(task),
            "request": _redact_inline_images(request),
        })

    logger.info(
        "Batch prepare summary — total tasks: %d | already done (skipped): %d | new requests: %d",
        len(tasks),
        skipped,
        len(entries),
    )
    if not entries:
        logger.warning("All tasks already present in %s — nothing new to submit.", output_path)

    paths["root"].mkdir(parents=True, exist_ok=True)
    shard_payloads = _split_request_shards(
        entries,
        request_lines,
        max_request_bytes=args.max_request_bytes,
    )
    shards: list[dict[str, Any]] = []
    for index, shard_payload in enumerate(shard_payloads, start=1):
        shard_suffix = suffix
        if len(shard_payloads) > 1:
            shard_suffix = f"{suffix}__part-{index:04d}"
        shard_paths = _artifact_paths(output_path, suffix=shard_suffix)
        shard_paths["root"].mkdir(parents=True, exist_ok=True)
        shard_paths["requests"].write_text(
            "\n".join(shard_payload["request_lines"]) + ("\n" if shard_payload["request_lines"] else ""),
            encoding="utf-8",
        )
        shards.append(
            {
                "index": index,
                "entries": shard_payload["entries"],
                "request_count": len(shard_payload["entries"]),
                "request_bytes": shard_payload["request_bytes"],
                "requests_path": str(shard_paths["requests"]),
                "output_raw_path": str(shard_paths["output_raw"]),
                "error_raw_path": str(shard_paths["error_raw"]),
            }
        )

    state = {
        "created_at": _now_iso(),
        "artifact_suffix": suffix,
        "benchmark": args.benchmark,
        "split": args.split,
        "task_source": args.task_source,
        "data_path": str(args.data_path),
        "dataset": args.dataset,
        "task": args.task,
        "media_mode": args.media_mode,
        "output_path": str(output_path),
        "requests_path": str(paths["requests"]),
        "output_raw_path": str(paths["output_raw"]),
        "error_raw_path": str(paths["error_raw"]),
        "max_request_bytes": args.max_request_bytes,
        "agent_config": agent_config,
        "benchmark_config": benchmark_config.to_snapshot_dict(split=args.split),
        "entries": entries,
        "shards": shards,
    }
    env.close()
    return state


def _state_path(args: argparse.Namespace) -> Path:
    explicit = getattr(args, "state_file", None)
    if explicit:
        return Path(explicit)
    output_path = Path(args.output)
    suffix = _artifact_suffix(
        dataset=args.dataset,
        task=args.task,
        split=args.split,
        task_source=args.task_source,
    )
    new_path = _artifact_paths(output_path, suffix=suffix)["state"]
    if new_path.exists():
        return new_path
    # Backward-compatibility fallback for older runs created before task-scoped
    # sidecars existed. Keep this only as a read path.
    legacy_scoped = output_path.parent / "batch" / f"{output_path.stem}{suffix}_batch_state.json"
    if legacy_scoped.exists():
        return legacy_scoped
    # Do not automatically reuse the old unscoped state filename here. On
    # multi-task datasets (for example heichole/autolaparo) that old naming
    # scheme could silently mix different tasks that share the same output_path.
    return new_path


def _load_state(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _openai_client(agent_config: dict[str, Any]):
    from openai import OpenAI  # noqa: PLC0415

    kwargs: dict[str, Any] = {}
    if agent_config.get("api_key"):
        kwargs["api_key"] = agent_config["api_key"]
    if agent_config.get("base_url"):
        kwargs["base_url"] = agent_config["base_url"]
    return OpenAI(**kwargs)


def _call_openai_with_retry(
    operation_name: str,
    func: Callable[[], Any],
    *,
    max_attempts: int = 5,
    initial_delay: float = 2.0,
    max_delay: float = 30.0,
) -> Any:
    from openai import APIConnectionError, APIStatusError, APITimeoutError, InternalServerError, RateLimitError  # noqa: PLC0415

    retryable_exceptions = (
        APIConnectionError,
        APITimeoutError,
        InternalServerError,
        RateLimitError,
        APIStatusError,
    )

    delay = initial_delay
    for attempt in range(1, max_attempts + 1):
        try:
            return func()
        except retryable_exceptions as exc:
            status_code = getattr(exc, "status_code", None)
            is_retryable_status = status_code == 429 or (status_code is not None and status_code >= 500)
            is_retryable_type = isinstance(exc, (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError))
            if attempt >= max_attempts or not (is_retryable_status or is_retryable_type):
                raise
            logger.warning(
                "%s failed on attempt %d/%d with %s (status=%s). Retrying in %.1fs.",
                operation_name,
                attempt,
                max_attempts,
                exc.__class__.__name__,
                status_code,
                delay,
            )
            time.sleep(delay)
            delay = min(delay * 2, max_delay)


def _prepare_or_load_state(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    state_path = _state_path(args)
    fresh_state = _build_prepare_state(args)
    fresh_task_ids = {str(entry["task_id"]) for entry in fresh_state.get("entries", [])}
    if state_path.exists():
        existing_state = _load_state(state_path)
        existing_task_ids = {str(entry["task_id"]) for entry in existing_state.get("entries", [])}
        same_signature = (
            existing_state.get("benchmark") == fresh_state.get("benchmark")
            and existing_state.get("dataset") == fresh_state.get("dataset")
            and existing_state.get("task") == fresh_state.get("task")
            and existing_state.get("split") == fresh_state.get("split")
            and existing_state.get("task_source") == fresh_state.get("task_source")
            and existing_state.get("output_path") == fresh_state.get("output_path")
        )
        if same_signature and existing_state.get("already_complete") and not fresh_state.get("entries"):
            return state_path, existing_state
        existing_shards = existing_state.get("shards") if isinstance(existing_state.get("shards"), list) else []
        has_batch = bool(existing_state.get("batch_id") or existing_state.get("batch_ids")) or any(
            isinstance(shard, dict) and shard.get("batch_id")
            for shard in existing_shards
        )
        if same_signature and has_batch and existing_task_ids == fresh_task_ids:
            return state_path, existing_state
        if existing_task_ids != fresh_task_ids:
            logger.info(
                "Refreshing batch state at %s — pending tasks changed from %d to %d after reading existing results.",
                state_path,
                len(existing_task_ids),
                len(fresh_task_ids),
            )
    _save_state(state_path, fresh_state)
    return state_path, fresh_state


def _wait_for_batch(client, batch_id: str, poll_interval: int) -> Any:
    terminal = {"completed", "failed", "expired", "cancelled"}
    while True:
        batch = client.batches.retrieve(batch_id)
        logger.info("Batch %s status: %s", batch_id, getattr(batch, "status", "unknown"))
        if getattr(batch, "status", None) in terminal:
            return batch
        time.sleep(max(poll_interval, 1))


def _to_plain_dict(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_plain_dict(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_plain_dict(v) for v in value]
    if hasattr(value, "model_dump"):
        return _to_plain_dict(value.model_dump())
    if hasattr(value, "__dict__"):
        return {
            key: _to_plain_dict(val)
            for key, val in vars(value).items()
            if not key.startswith("_")
        }
    return str(value)


def _extract_message_content(body: dict[str, Any]) -> str:
    choices = body.get("choices", [])
    if not choices:
        return ""
    message = (choices[0] or {}).get("message", {}) if isinstance(choices[0], dict) else {}
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in {"text", "output_text"}:
                text = item.get("text")
                if isinstance(text, str):
                    texts.append(text)
        return "\n".join(texts)
    return str(content)


def _usage_from_batch_body(body: dict[str, Any]) -> dict[str, int]:
    usage_obj = body.get("usage", {}) if isinstance(body.get("usage"), dict) else {}
    usage = {
        "prompt_tokens": int(usage_obj.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage_obj.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage_obj.get("total_tokens", 0) or 0),
    }
    prompt_details = usage_obj.get("prompt_tokens_details", {})
    if isinstance(prompt_details, dict) and prompt_details.get("cached_tokens") is not None:
        usage["cached_prompt_tokens"] = int(prompt_details.get("cached_tokens", 0) or 0)
    return usage


def _download_file_text(client, file_id: str | None) -> str:
    if not file_id:
        return ""
    response = client.files.content(file_id)
    text = getattr(response, "text", None)
    if isinstance(text, str):
        return text
    if callable(text):
        return text()
    content = getattr(response, "content", None)
    if isinstance(content, bytes):
        return content.decode("utf-8")
    return str(response)


def _build_episode_from_batch_entry(
    entry: dict[str, Any],
    request_line: dict[str, Any] | None,
    response_line: dict[str, Any] | None,
    error_line: dict[str, Any] | None,
    agent,
    env,
    runner: BatchRunner,
) -> EpisodeRecord:
    task = entry["task"]
    idx = int(entry["idx"])
    task_id = entry["task_id"]
    obs, _info = env.reset(options={"task": task})
    agent._contract.set_runtime_context(obs)
    request_body = (
        (request_line or {}).get("body")
        or (entry.get("request") or {}).get("body")
        or {}
    )
    request_messages = list(request_body.get("messages", []))
    agent.reset()

    if response_line is None:
        error_payload = error_line.get("error") if isinstance(error_line, dict) else None
        error_message = "Missing batch response."
        if isinstance(error_payload, dict):
            error_message = str(error_payload.get("message") or error_message)
        step_records = [
            StepRecord(
                step=0,
                action=None,
                reasoning=None,
                observation=obs,
                reward=0.0,
                terminated=False,
                truncated=False,
                tool_success=False,
                validation=ValidationResult(),
                elapsed=0.0,
                raw_request=request_messages,
                raw_response="",
                error=error_message,
            )
        ]
        metadata = {
            "agent_config": runner._snapshot_agent_config(),
            "env_config": runner._snapshot_env_config(),
        }
        metadata.update(runner._build_episodic_metadata(task, step_records))
        return EpisodeRecord(
            task_id=task_id,
            idx=idx,
            steps=step_records,
            total_reward=0.0,
            terminated=False,
            truncated=False,
            chat=list(env.chat.full_messages),
            usage={},
            cost={},
            elapsed=0.0,
            metadata=metadata,
        )

    body = ((response_line.get("response") or {}).get("body") or {})
    raw_content = _extract_message_content(body)
    usage = _usage_from_batch_body(body)
    online_cost = agent._estimate_cost(usage)
    cost = {
        key: (round(float(value) * 0.5, 6) if isinstance(value, (int, float)) else value)
        for key, value in online_cost.items()
    }
    parsed = agent._contract.parse(LLMResponse(content=raw_content, raw=body))

    if isinstance(parsed, ParsedText):
        next_obs, reward, terminated, truncated, info = env.step(parsed.text)
        step_records = [
            StepRecord(
                step=0,
                action=None,
                reasoning=parsed.reasoning,
                direct_answer=parsed.text,
                observation=next_obs,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                tool_success=info.get("tool_success", True),
                validation=info.get("validation", ValidationResult()),
                elapsed=0.0,
                raw_request=request_messages,
                raw_response=parsed.raw or raw_content,
                error="",
            )
        ]
        metadata = {
            "agent_config": runner._snapshot_agent_config(),
            "env_config": runner._snapshot_env_config(),
        }
        metadata.update(runner._build_episodic_metadata(task, step_records))
        termination_task = "success" if terminated else "max_steps_exceeded" if truncated else None
        if termination_task is not None:
            metadata["termination_task"] = termination_task
        return EpisodeRecord(
            task_id=task_id,
            idx=idx,
            steps=step_records,
            total_reward=reward,
            terminated=terminated,
            truncated=truncated,
            chat=list(env.chat.full_messages),
            usage=usage,
            cost=cost,
            elapsed=0.0,
            metadata=metadata,
        )

    step_records = [
        StepRecord(
            step=0,
            action=None,
            reasoning=None,
            observation=obs,
            reward=0.0,
            terminated=False,
            truncated=False,
            tool_success=False,
            validation=ValidationResult(),
            elapsed=0.0,
            raw_request=request_messages,
            raw_response=raw_content,
            error=getattr(parsed, "reason", "Failed to parse OpenAI Batch response."),
        )
    ]
    metadata = {
        "agent_config": runner._snapshot_agent_config(),
        "env_config": runner._snapshot_env_config(),
    }
    metadata.update(runner._build_episodic_metadata(task, step_records))
    return EpisodeRecord(
        task_id=task_id,
        idx=idx,
        steps=step_records,
        total_reward=0.0,
        terminated=False,
        truncated=False,
        chat=list(env.chat.full_messages),
        usage=usage,
        cost=cost,
        elapsed=0.0,
        metadata=metadata,
    )


def _write_episodic_jsonl(path: Path, records: list[EpisodeRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(redact_inline_images=True), default=str) + "\n")


def _prepare(args: argparse.Namespace) -> None:
    state = _build_prepare_state(args)
    _save_state(_state_path(args), state)
    logger.info("Prepared %d batch request(s).", len(state["entries"]))
    shards = _state_shards(state)
    if len(shards) == 1:
        logger.info("Requests JSONL: %s", shards[0]["requests_path"])
    else:
        logger.info("Prepared %d request shards.", len(shards))
    logger.info("State JSON    : %s", _state_path(args))


def _submit(args: argparse.Namespace) -> None:
    state_path, state = _prepare_or_load_state(args)
    if not state.get("entries"):
        logger.warning("No new batch entries to submit — all tasks are already present in the output file. Exiting.")
        state["already_complete"] = True
        _save_state(state_path, state)
        return
    client = _openai_client(state["agent_config"])
    shards = _state_shards(state)
    input_file_ids: list[str] = []
    batch_ids: list[str] = []

    for shard in shards:
        shard_index = int(shard.get("index", 1))
        shard_label = f"shard {shard_index}/{len(shards)}"
        requests_path = Path(shard["requests_path"])

        with requests_path.open("rb") as handle:
            file_obj = _call_openai_with_retry(
                f"OpenAI batch input upload ({shard_label})",
                lambda: client.files.create(file=handle, purpose="batch"),
            )
        batch_obj = _call_openai_with_retry(
            f"OpenAI batch creation ({shard_label})",
            lambda: client.batches.create(
                input_file_id=file_obj.id,
                endpoint="/v1/chat/completions",
                completion_window=args.completion_window,
                metadata={
                    "benchmark": state["benchmark"],
                    "output_path": state["output_path"],
                    "task_source": state["task_source"],
                    "shard_index": str(shard_index),
                    "shard_count": str(len(shards)),
                },
            ),
        )

        shard["input_file_id"] = file_obj.id
        shard["batch_id"] = batch_obj.id
        shard["batch"] = _to_plain_dict(batch_obj)
        input_file_ids.append(file_obj.id)
        batch_ids.append(batch_obj.id)

        logger.info(
            "Uploaded batch input file (%s): %s | requests=%d | bytes=%d",
            shard_label,
            file_obj.id,
            int(shard.get("request_count", len(shard.get("entries", []))) or 0),
            int(shard.get("request_bytes", 0) or 0),
        )
        logger.info("Created batch job        (%s): %s", shard_label, batch_obj.id)

        if args.wait:
            batch_obj = _wait_for_batch(client, batch_obj.id, args.poll_interval)
            shard["batch"] = _to_plain_dict(batch_obj)
            logger.info("Final batch status (%s): %s", shard_label, getattr(batch_obj, "status", "unknown"))

    state["shards"] = shards
    if len(shards) == 1:
        state["input_file_id"] = input_file_ids[0]
        state["batch_id"] = batch_ids[0]
        state["batch"] = shards[0].get("batch")
    else:
        state["input_file_ids"] = input_file_ids
        state["batch_ids"] = batch_ids
    state["submitted_at"] = _now_iso()
    _save_state(state_path, state)


def _status(args: argparse.Namespace) -> None:
    state_path = Path(args.state_file) if args.state_file else None
    if state_path is None or not state_path.exists():
        raise ValueError("--state-file is required for status unless it already exists next to --output.")
    state = _load_state(state_path)
    client = _openai_client(state["agent_config"])
    shards = _state_shards(state)
    if args.batch_id and len(shards) != 1:
        raise ValueError("--batch-id override is supported only for single-shard batches.")

    if len(shards) == 1:
        batch_id = args.batch_id or shards[0].get("batch_id")
        if not batch_id:
            raise ValueError("No batch_id found in state file. Submit the batch first or pass --batch-id.")
        batch_obj = client.batches.retrieve(batch_id)
        shards[0]["batch"] = _to_plain_dict(batch_obj)
        state["batch"] = shards[0]["batch"]
        payload: Any = state["batch"]
    else:
        payload = []
        for shard in shards:
            batch_id = shard.get("batch_id")
            if not batch_id:
                raise ValueError("One or more shard batch_ids are missing. Submit the batch first.")
            batch_obj = client.batches.retrieve(batch_id)
            shard["batch"] = _to_plain_dict(batch_obj)
            payload.append(
                {
                    "index": shard.get("index"),
                    "request_count": shard.get("request_count"),
                    "request_bytes": shard.get("request_bytes"),
                    "batch": shard["batch"],
                }
            )
        state["shards"] = shards
    _save_state(state_path, state)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _fetch(args: argparse.Namespace) -> None:
    state_path, state = _prepare_or_load_state(args)

    if state.get("already_complete"):
        logger.info("All tasks were already present in the output file — nothing to fetch. Skipping.")
        return

    client = _openai_client(state["agent_config"])
    response_map: dict[str, dict[str, Any]] = {}
    request_map: dict[str, dict[str, Any]] = {}
    error_map: dict[str, dict[str, Any]] = {}
    shards = _state_shards(state)
    if args.batch_id and len(shards) != 1:
        raise ValueError("--batch-id override is supported only for single-shard batches.")

    for shard in shards:
        batch_id = args.batch_id or shard.get("batch_id")
        if not batch_id:
            raise ValueError("No batch_id found. Run submit first or pass --batch-id.")

        batch_obj = client.batches.retrieve(batch_id)
        shard["batch"] = _to_plain_dict(batch_obj)

        output_text = _download_file_text(client, getattr(batch_obj, "output_file_id", None))
        error_text = _download_file_text(client, getattr(batch_obj, "error_file_id", None))

        if output_text and shard.get("output_raw_path"):
            Path(shard["output_raw_path"]).write_text(output_text, encoding="utf-8")
        if error_text and shard.get("error_raw_path"):
            Path(shard["error_raw_path"]).write_text(error_text, encoding="utf-8")

        for line in output_text.splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            response_map[str(payload.get("custom_id"))] = payload

        requests_path = Path(shard["requests_path"])
        if requests_path.exists():
            for line in requests_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                payload = json.loads(line)
                request_map[str(payload.get("custom_id"))] = payload

        for line in error_text.splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            error_map[str(payload.get("custom_id"))] = payload

    state["shards"] = shards
    if len(shards) == 1:
        state["batch"] = shards[0].get("batch")
    state["fetched_at"] = _now_iso()

    benchmark_config = BenchmarkConfig.from_dict(state["benchmark_config"])
    benchmark = build_benchmark(state["benchmark"], config=benchmark_config)
    env = benchmark.make_env()
    agent = build_agent("openai", dict(state["agent_config"]))
    runner = BatchRunner(env=env, agent=agent, verbose=False)

    records = [
        _build_episode_from_batch_entry(
            entry,
            request_map.get(entry["custom_id"]),
            response_map.get(entry["custom_id"]),
            error_map.get(entry["custom_id"]),
            agent,
            env,
            runner,
        )
        for entry in state["entries"]
    ]

    output_path = Path(state["output_path"])

    # Merge with any pre-existing results that were skipped during prepare
    existing_task_ids = _load_existing_task_ids(output_path)
    existing_lines: list[str] = []
    if existing_task_ids and output_path.exists():
        with output_path.open(encoding="utf-8") as fh:
            existing_lines = [ln for ln in fh if ln.strip()]

    new_task_ids = {r.task_id for r in records}
    if existing_lines:
        # Keep existing records whose task_id is NOT in this batch (avoid duplication)
        kept_existing: list[str] = []
        for ln in existing_lines:
            try:
                rec = json.loads(ln)
                if str(rec.get("task_id", "")) not in new_task_ids:
                    kept_existing.append(ln.rstrip("\n"))
            except json.JSONDecodeError:
                pass
        logger.info(
            "Merge summary — existing records kept: %d | new batch records: %d | total: %d",
            len(kept_existing),
            len(records),
            len(kept_existing) + len(records),
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            for ln in kept_existing:
                fh.write(ln + "\n")
            for record in records:
                fh.write(json.dumps(record.to_dict(redact_inline_images=True), default=str) + "\n")
        all_records_for_summary = records  # usage/summary only covers new batch
    else:
        _write_episodic_jsonl(output_path, records)
        all_records_for_summary = records

    usage_json = _write_usage_summary(output_path, "openai", state["agent_config"], all_records_for_summary)
    if usage_json is not None:
        _log_usage_summary(all_records_for_summary)

    summary = runner.summary(all_records_for_summary)
    print("\n" + "=" * 60)
    print("OPENAI BATCH IMPORT COMPLETE")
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
                split=state["split"],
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

    _save_state(state_path, state)
    env.close()


def main() -> None:
    args = _parse_args()
    if args.action == "prepare":
        _prepare(args)
    elif args.action == "submit":
        _submit(args)
    elif args.action == "status":
        _status(args)
    elif args.action == "fetch":
        _fetch(args)
    else:
        raise ValueError(f"Unsupported action {args.action!r}.")


if __name__ == "__main__":
    main()
