#!/usr/bin/env python3
"""Turn-based Anthropic Message Batch runner for SurgAgentGym."""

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
from scripts.run_openai_batch import DEFAULT_MAX_REQUEST_BYTES, _artifact_suffix
from scripts.run_openai_batch_loop import (
    _accumulate_counts,
    _build_error_step,
    _build_benchmark_config,
    _checkpoint_completed_episodes,
    _complete_episode,
    _empty_cost,
    _empty_usage,
    _is_complete_existing_record,
    _merge_records_into_output,
    _snapshot_env_state,
    _task_ids_for,
)
from configs import CONDITIONS
from surgagent.agents.claude_agent import ClaudeAgent
from surgagent.agents.structured_output.base import LLMResponse, ParsedText
from surgagent.core.schema import AgentStep, StepRecord, ToolSchema, ValidationResult
from surgagent.runners.batch import BatchRunner
from surgagent.utils.logging import get_logger

logger = get_logger(__name__)


def _call_anthropic_with_retry(label: str, func, *, attempts: int = 3, delay: float = 5.0):
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= attempts:
                break
            wait = delay * attempt
            logger.warning("%s failed on attempt %d/%d: %s. Retrying in %.1fs.", label, attempt, attempts, exc, wait)
            time.sleep(wait)
    raise last_exc  # type: ignore[misc]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-turn Anthropic Message Batch runner for SurgAgentGym")
    p.add_argument("--benchmark", required=True)
    p.add_argument("--data-path", default="data")
    p.add_argument("--dataset", default="")
    p.add_argument("--task", default="")
    p.add_argument("--media-mode", default="auto", choices=["auto", "image", "video", "both"])
    p.add_argument("--agent-config", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--task-source", default="downsample", choices=["debug", "main", "downsample", "hard"])
    p.add_argument("--output", required=True)
    p.add_argument("--max-tasks", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--reasoning-mode", default=None, choices=["on", "off"])
    p.add_argument("--enable-cot-prompt", action="store_true")
    p.add_argument("--condition", default="C1", choices=list(CONDITIONS))
    p.add_argument("--visual-config", default="V1")
    p.add_argument("--no-tool", action="store_true")
    p.add_argument("--contract", default=None)
    p.add_argument("--poll-interval", type=int, default=60)
    p.add_argument("--max-request-bytes", type=int, default=DEFAULT_MAX_REQUEST_BYTES)
    p.add_argument("--skip-eval", action="store_true")
    return p.parse_args()


def _normalize_agent_config(args: argparse.Namespace) -> dict[str, Any]:
    agent_config = load_agent_config(args.agent_config)
    provider = agent_config.get("provider", "claude")
    if provider != "claude":
        raise ValueError("Claude Batch loop requires provider=claude.")

    agent_config["provider"] = "claude"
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
    if args.contract is not None:
        agent_config["contract"] = args.contract

    if not agent_config.get("model"):
        raise ValueError("Model is required. Pass --model or set it in --agent-config.")

    _normalize_contract_label("claude", agent_config)
    return agent_config


def _claude_client(agent_config: dict[str, Any]):
    import anthropic  # noqa: PLC0415

    kwargs: dict[str, Any] = {}
    if agent_config.get("api_key"):
        kwargs["api_key"] = agent_config["api_key"]
    if agent_config.get("base_url"):
        kwargs["base_url"] = agent_config["base_url"]
    return anthropic.Anthropic(**kwargs)


def _artifact_root(output_path: Path) -> Path:
    # Override-able via BATCH_ARTIFACT_ROOT (e.g. point at $HPCVAULT to keep
    # round artifacts off Lustre /anvme which has been hitting ENOSPC). The
    # contract subdir (c2 / c2r / no_tool / ...) is mirrored into the new root
    # so different output dirs do not collide. Suffix preserves the original
    # ".claude_batch_loop" leaf for backward-compatible tooling.
    override = os.environ.get("BATCH_ARTIFACT_ROOT")
    if override:
        return Path(override) / output_path.parent.name / ".claude_batch_loop"
    return output_path.parent / ".claude_batch_loop"


def _round_paths(
    output_path: Path,
    *,
    artifact_suffix: str,
    round_idx: int,
    shard_idx: int,
) -> dict[str, Path]:
    root = _artifact_root(output_path)
    base = f"{output_path.stem}{artifact_suffix}_round-{round_idx:04d}_shard-{shard_idx:04d}"
    return {
        "root": root,
        "requests": root / f"{base}_requests.jsonl",
        "output_raw": root / f"{base}_output.jsonl",
    }


def _build_request_for_episode(agent: ClaudeAgent, episode: dict[str, Any]) -> dict[str, Any]:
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
    system_prompt, claude_messages = agent._split_system_and_convert_messages(agent._conversation)
    params = {
        "model": agent.config.get("model", "claude-haiku-4-5-20251001"),
        "system": system_prompt,
        "messages": claude_messages,
        "temperature": agent.config.get("temperature", 0.0),
        "max_tokens": agent.config.get("max_tokens", 1024),
        **agent._prompt_cache_request_kwargs(),
        **agent._contract.request_kwargs(agent._tool_schemas),
    }
    return {
        "custom_id": str(episode["task_id"]),
        "params": params,
        "raw_messages": deepcopy(agent._conversation),
    }


def _result_to_dict(result: Any) -> dict[str, Any]:
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json")
    if hasattr(result, "dict"):
        return result.dict()
    return dict(result)


def _apply_batch_results(
    *,
    agent: ClaudeAgent,
    env,
    episodes: list[dict[str, Any]],
    request_map: dict[str, dict[str, Any]],
    result_map: dict[str, Any],
) -> None:
    for episode in episodes:
        request_line = request_map.get(str(episode["task_id"]), {})
        result_line = result_map.get(str(episode["task_id"]))
        request_messages = list(request_line.get("raw_messages") or [])

        from scripts.run_openai_batch_loop import _restore_env_state, _serialize_step_record  # noqa: PLC0415

        _restore_env_state(env, episode["env_state"])
        obs = deepcopy(episode["current_observation"])
        agent.reset()
        agent._contract.set_runtime_context(obs)

        result = getattr(result_line, "result", None)
        result_type = getattr(result, "type", None)
        if result_type != "succeeded":
            error = getattr(result, "error", None)
            message = getattr(error, "message", None) or f"Anthropic batch result: {result_type or 'missing'}"
            step = _build_error_step(
                episode,
                request_messages=request_messages,
                raw_response=json.dumps(_result_to_dict(result_line), default=str) if result_line else "",
                error_message=str(message),
            )
            episode["step_records"].append(_serialize_step_record(step))
            episode["elapsed"] = float(step.elapsed)
            episode["status"] = "completed"
            episode["truncated"] = True
            episode["chat_messages"] = deepcopy(env.chat.full_messages)
            continue

        message_obj = getattr(result, "message")
        usage = ClaudeAgent._usage(message_obj)
        usage["total_tokens"] = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
        online_cost = agent._estimate_cost(usage)
        cost = {
            key: (round(float(value) * 0.5, 6) if isinstance(value, (int, float)) else value)
            for key, value in online_cost.items()
        }
        _accumulate_counts(episode["usage"], usage)
        _accumulate_counts(episode["cost"], cost)

        raw_content = ClaudeAgent._response_content(message_obj)
        response = LLMResponse(
            content=raw_content,
            tool_calls=ClaudeAgent._response_tool_calls(message_obj),
            raw=message_obj,
        )
        parsed = agent._contract.parse(response)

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
                error_message=getattr(parsed, "reason", "Failed to parse Anthropic Batch response."),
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


def _run_round(
    *,
    client,
    agent: ClaudeAgent,
    env,
    runner: BatchRunner,
    output_path: Path,
    artifact_suffix: str,
    episodes: list[dict[str, Any]],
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

        batch_requests = [
            {
                "custom_id": request["custom_id"],
                "params": request["params"],
            }
            for request in requests_for_lines(shard["request_lines"])
        ]
        batch_obj = _call_anthropic_with_retry(
            f"Anthropic batch creation (round {round_idx}, shard {shard_idx})",
            lambda: client.messages.batches.create(requests=batch_requests),
        )
        logger.info(
            "Round %d shard %d submitted: batch=%s requests=%d bytes=%d",
            round_idx,
            shard_idx,
            batch_obj.id,
            len(shard["entries"]),
            int(shard.get("request_bytes", 0) or 0),
        )

        while True:
            batch_obj = _call_anthropic_with_retry(
                f"Anthropic batch retrieve (round {round_idx}, shard {shard_idx})",
                lambda: client.messages.batches.retrieve(batch_obj.id),
            )
            status = getattr(batch_obj, "processing_status", "unknown")
            logger.info("Round %d shard %d status: %s", round_idx, shard_idx, status)
            if status == "ended":
                break
            time.sleep(max(poll_interval, 1))

        result_items = _call_anthropic_with_retry(
            f"Anthropic batch results download (round {round_idx}, shard {shard_idx})",
            lambda: list(client.messages.batches.results(batch_obj.id)),
        )
        paths["output_raw"].write_text(
            "\n".join(json.dumps(_result_to_dict(item), default=str) for item in result_items) + "\n",
            encoding="utf-8",
        )

        request_map = {
            str(payload.get("custom_id")): payload
            for payload in requests_for_lines(shard["request_lines"])
        }
        result_map = {str(getattr(item, "custom_id", "")): item for item in result_items}
        _apply_batch_results(
            agent=agent,
            env=env,
            episodes=list(shard["entries"]),
            request_map=request_map,
            result_map=result_map,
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
    agent: ClaudeAgent,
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
                "Single Anthropic Batch request exceeds --max-request-bytes "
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


def requests_for_lines(lines: list[str]) -> list[dict[str, Any]]:
    return [json.loads(line) for line in lines if line.strip()]


def main() -> None:
    args = _parse_args()
    agent_config = _normalize_agent_config(args)
    no_tool = bool(agent_config.get("no_tool"))
    benchmark_config = _build_benchmark_config(args, no_tool=no_tool)
    if not no_tool and agent_config.get("max_frames") is not None:
        benchmark_config.env_kwargs["max_frames"] = agent_config["max_frames"]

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
    completed_task_ids = {task_id for task_id in task_ids if task_id in existing_task_ids}
    logger.info(
        "Claude batch loop prepare summary — total tasks: %d | already done (skipped): %d | new requests: %d",
        len(tasks),
        len(completed_task_ids),
        len(tasks) - len(completed_task_ids),
    )
    if len(completed_task_ids) == len(tasks):
        logger.warning("All tasks already present in %s — nothing new to submit.", output_path)
        return

    env = benchmark.make_env()
    agent = build_agent("claude", dict(agent_config))
    contract_obj = getattr(agent, "_contract", None) or getattr(agent, "contract", None)
    if contract_obj is not None and hasattr(contract_obj, "set_data_root"):
        contract_obj.set_data_root(args.data_path)
    runner = BatchRunner(env=env, agent=agent, verbose=False)

    episodes: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        task_id = task_ids[idx]
        if task_id in existing_task_ids:
            continue
        obs, _info = env.reset(options={"task": task})
        task_payload = task.to_dict() if hasattr(task, "to_dict") else dict(task)
        episodes.append({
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
        })

    client = _claude_client(agent_config)
    round_idx = 0
    while any(episode.get("status") == "active" for episode in episodes):
        round_idx += 1
        logger.info(
            "Starting Claude batch round %d with %d active episode(s).",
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
            poll_interval=args.poll_interval,
            max_request_bytes=args.max_request_bytes,
            round_idx=round_idx,
        )

    records = [
        _complete_episode(episode, env, runner)
        for episode in episodes
        if (
            not episode.get("checkpointed")
            and (episode.get("terminated") or episode.get("truncated"))
        )
    ]
    kept_existing = _merge_records_into_output(output_path, records)
    logger.info(
        "Final merge summary — existing records kept: %d | new batch-loop records: %d",
        kept_existing,
        len(records),
    )

    current_records = [
        _complete_episode(episode, env, runner)
        for episode in episodes
        if episode.get("terminated") or episode.get("truncated")
    ]
    all_records = BatchRunner._load_existing(output_path)
    usage_json = _write_usage_summary(output_path, "claude", agent_config, current_records)
    if usage_json is not None:
        _log_usage_summary(current_records)

    summary = runner.summary(all_records)
    print("\n" + "=" * 60)
    print("CLAUDE BATCH LOOP COMPLETE")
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
            all_records,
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
