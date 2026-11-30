#!/usr/bin/env python3
"""Recover successful OpenAI Batch-loop raw outputs into an episodic JSONL.

This is intentionally conservative: it imports only successful raw batch
responses for one dataset/task pair. Missing/error responses are left out so a
normal rerun can skip recovered task ids and submit only the remaining tasks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import envs  # noqa: F401

from scripts.run_batch import build_agent, build_benchmark
from scripts.run_openai_batch import (
    DEFAULT_MAX_REQUEST_BYTES,
    _build_episode_from_batch_entry,
    _write_episodic_jsonl,
)
from scripts.run_openai_batch_loop import (
    _build_benchmark_config,
    _normalize_agent_config,
)
from configs import CONDITIONS
from surgagent.runners.batch import BatchRunner


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recover successful unsuffixed .batch_loop outputs into a final JSONL."
    )
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--data-path", default="data")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--task-source",
        default="main",
        choices=["debug", "main", "downsample"],
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--agent-config", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--media-mode", default="auto", choices=["auto", "image", "video", "both"])
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--reasoning-mode", default=None, choices=["on", "off"])
    parser.add_argument("--condition", default="C0", choices=list(CONDITIONS))
    parser.add_argument("--visual-config", default="V1")
    parser.add_argument("--no-tool", action="store_true")
    parser.add_argument("--artifact-root", default=None)
    parser.add_argument("--artifact-stem", default=None)
    parser.add_argument(
        "--task-prefix",
        default=None,
        help="Optional custom_id prefix for matching raw Batch rows. Defaults to '<dataset>-<task>-'.",
    )
    parser.add_argument("--max-request-bytes", type=int, default=DEFAULT_MAX_REQUEST_BYTES)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write recovered records. Without this flag, only print a recovery summary.",
    )
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help="Rebuild records whose task ids already exist in the output, avoiding duplicates.",
    )
    return parser.parse_args()


def _read_jsonl_map(paths: list[Path], *, task_prefix: str) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                custom_id = str(payload.get("custom_id", ""))
                if custom_id.startswith(task_prefix):
                    records[custom_id] = payload
    return records


def _task_jsonl_path(args: argparse.Namespace) -> Path:
    suffix = {
        "debug": "_debug",
        "downsample": "_downsample",
        "main": "",
    }[args.task_source]
    return Path(args.data_path) / args.dataset / args.split / f"{args.task}{suffix}.jsonl"


def _raw_tasks_by_id(args: argparse.Namespace) -> dict[str, dict]:
    path = _task_jsonl_path(args)
    if not path.exists():
        return {}

    tasks: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            task_id = str(payload.get("id", ""))
            if task_id:
                tasks[task_id] = payload
    return tasks


def _merge_raw_task_payload(task_payload: dict, raw_payload: dict | None) -> dict:
    if not raw_payload:
        return task_payload

    merged = dict(task_payload)
    # Empty lists are valid labels for detection tasks ("nothing present"), so
    # preserve raw answers with an explicit key check instead of truthiness.
    for key in ("answer", "ground_truth"):
        if key in raw_payload and key not in merged:
            merged[key] = raw_payload[key]

    raw_metadata = raw_payload.get("metadata")
    if isinstance(raw_metadata, dict):
        task_metadata = merged.get("metadata")
        metadata = dict(raw_metadata)
        if isinstance(task_metadata, dict):
            metadata.update(task_metadata)
        merged["metadata"] = metadata

    return merged


def _next_backup_path(path: Path) -> Path:
    base = path.with_suffix(path.suffix + ".before_batch_loop_recovery.bak")
    if not base.exists():
        return base

    idx = 2
    while True:
        candidate = path.with_suffix(path.suffix + f".before_batch_loop_recovery.{idx}.bak")
        if not candidate.exists():
            return candidate
        idx += 1


def _existing_lines_by_task_id(path: Path) -> tuple[list[str], set[str]]:
    if not path.exists():
        return [], set()
    lines: list[str] = []
    task_ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            task_id = str(payload.get("task_id", ""))
            if task_id:
                task_ids.add(task_id)
                lines.append(json.dumps(payload, default=str))
    return lines, task_ids


def main() -> None:
    args = _parse_args()
    output_path = Path(args.output)
    artifact_root = Path(args.artifact_root) if args.artifact_root else output_path.parent / ".batch_loop"
    artifact_stem = args.artifact_stem or output_path.stem
    task_prefix = args.task_prefix or f"{args.dataset}-{args.task}-"

    response_map = _read_jsonl_map(
        sorted(artifact_root.glob(f"{artifact_stem}_round-*_shard-*_output.jsonl")),
        task_prefix=task_prefix,
    )
    request_map = _read_jsonl_map(
        sorted(artifact_root.glob(f"{artifact_stem}_round-*_shard-*_requests.jsonl")),
        task_prefix=task_prefix,
    )

    agent_config = _normalize_agent_config(args)
    # Recovery only parses saved Batch responses; it never sends API requests.
    # OpenAIAgent still constructs a client, so provide a harmless placeholder
    # when the environment does not expose a real key.
    agent_config.setdefault("api_key", "sk-recovery-placeholder")
    benchmark_config = _build_benchmark_config(args, no_tool=bool(agent_config.get("no_tool")))
    benchmark = build_benchmark(args.benchmark, config=benchmark_config)
    tasks = benchmark.load_tasks(split=args.split)
    raw_task_by_id = _raw_tasks_by_id(args)
    env = benchmark.make_env()
    agent = build_agent("openai", dict(agent_config))
    runner = BatchRunner(env=env, agent=agent, verbose=False)

    existing_lines, existing_task_ids = _existing_lines_by_task_id(output_path)
    entries: list[dict] = []
    for idx, task in enumerate(tasks):
        task_id = str(BatchRunner._task_id_for(task, idx))
        if task_id not in response_map:
            continue
        if task_id in existing_task_ids and not args.replace_existing:
            continue
        task_payload = task.to_dict() if hasattr(task, "to_dict") else dict(task)
        task_payload = _merge_raw_task_payload(task_payload, raw_task_by_id.get(task_id))
        entries.append(
            {
                "custom_id": task_id,
                "idx": idx,
                "task_id": task_id,
                "task": task_payload,
            }
        )

    records = [
        _build_episode_from_batch_entry(
            entry,
            request_map.get(entry["custom_id"]),
            response_map.get(entry["custom_id"]),
            None,
            agent,
            env,
            runner,
        )
        for entry in entries
    ]
    for record, entry in zip(records, entries, strict=True):
        raw_payload = raw_task_by_id.get(str(entry["task_id"]), {})
        gt_raw = raw_payload.get("answer", raw_payload.get("ground_truth"))
        if gt_raw is not None:
            record.metadata.setdefault("ground_truth", gt_raw)
    env.close()

    new_task_ids = {str(record.task_id) for record in records}
    kept_existing_lines: list[str] = []
    for line in existing_lines:
        payload = json.loads(line)
        if str(payload.get("task_id", "")) not in new_task_ids:
            kept_existing_lines.append(line)

    print(
        json.dumps(
            {
                "artifact_root": str(artifact_root),
                "artifact_stem": artifact_stem,
                "dataset": args.dataset,
                "task": args.task,
                "successful_raw_responses": len(response_map),
                "matching_new_records": len(records),
                "existing_records_kept": len(kept_existing_lines),
                "would_write_total": len(kept_existing_lines) + len(records),
                "output": str(output_path),
                "write": bool(args.write),
                "replace_existing": bool(args.replace_existing),
            },
            indent=2,
        )
    )

    if not args.write:
        return

    if output_path.exists():
        backup_path = _next_backup_path(output_path)
        shutil.copy2(output_path, backup_path)
        print(f"Backup written: {backup_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if kept_existing_lines:
        with output_path.open("w", encoding="utf-8") as handle:
            for line in kept_existing_lines:
                handle.write(line + "\n")
            for record in records:
                handle.write(json.dumps(record.to_dict(redact_inline_images=True), default=str) + "\n")
    else:
        _write_episodic_jsonl(output_path, records)


if __name__ == "__main__":
    main()
