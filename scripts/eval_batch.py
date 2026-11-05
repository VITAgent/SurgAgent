#!/usr/bin/env python3
"""
CLI script: evaluate an existing episodic JSONL file without re-running inference.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Make sure the project root is on sys.path when running as a script
sys.path.insert(0, str(Path(__file__).parent.parent))

import envs  # noqa: F401 – registers built-in environments

from scripts.run_batch import build_benchmark
from surgagent.benchmark.base import BenchmarkConfig
from surgagent.runners.batch import BatchRunner


def _eval_output_paths(episodic_path: Path, output_root: Path | None = None) -> tuple[Path, Path]:
    parts = episodic_path.parts
    # Map a rollout root to its eval root, preserving the sub-path (v1/<mode>/…).
    # Most-specific match first so results_debug doesn't get caught by the
    # generic "results".
    root_map = [
        ("results_debug", "eval_results_debug"),
        ("results", "eval_results"),
    ]
    if output_root is not None:
        source_root = next((r for r, _ in root_map if r in parts), "results")
        if source_root in parts:
            idx = parts.index(source_root)
            eval_dir = output_root.joinpath(*parts[idx + 1 : -1])
        else:
            eval_dir = output_root
    else:
        eval_dir = Path("eval_results")
        for src_root, eval_root in root_map:
            if src_root in parts:
                idx = parts.index(src_root)
                eval_dir = Path(eval_root).joinpath(*parts[idx + 1 : -1])
                break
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


def _relocate_eval_outputs(episodic_path: Path, output_root: Path | None = None) -> tuple[Path, Path]:
    target_json, target_csv = _eval_output_paths(episodic_path, output_root=output_root)
    legacy_json, legacy_csv = _legacy_eval_output_paths(episodic_path)

    if legacy_json.exists() and legacy_json != target_json:
        target_json.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(legacy_json), str(target_json))
    if legacy_csv.exists() and legacy_csv != target_csv:
        target_csv.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(legacy_csv), str(target_csv))

    return target_json, target_csv


def _should_skip_default_task(dataset_name: str, task_name: str) -> bool:
    return (task_name, dataset_name) not in {
        ("tool_detection", "cholect50"),
        ("tool_localization", "cholect50"),
        ("tool_detection", "pitvis"),
        ("tool_detection", "cataracts"),
        ("tool_detection", "autolaparo"),
        ("tool_detection", "grasp"),
        ("triplet_detection", "cholect50"),
        ("phase_recognition", "cholec80"),
        ("phase_recognition", "autolaparo"),
        ("phase_recognition", "grasp"),
        ("phase_recognition", "pitvis"),
        ("phase_recognition", "multibypass140"),
        ("cvs_assessment", "cholec80-CVS"),
        ("action_recognition", "heichole"),
        ("skill_assessment", "heichole"),
    }


def _discover_task_names(data_path: Path, dataset_name: str, split: str, task_source: str) -> list[str]:
    dataset_dir = data_path / dataset_name / split
    if not dataset_dir.exists():
        return []

    if task_source == "debug":
        suffix = "_debug.jsonl"
        paths = [
            p for p in dataset_dir.glob("*_debug.jsonl")
            if not p.name.endswith("_downsample.jsonl")
        ]
    elif task_source == "main":
        suffix = ".jsonl"
        paths = [
            p for p in dataset_dir.glob("*.jsonl")
            if not p.name.endswith("_debug.jsonl") and not p.name.endswith("_downsample.jsonl")
        ]
    elif task_source == "downsample":
        suffix = "_downsample.jsonl"
        paths = list(dataset_dir.glob("*_downsample.jsonl"))
    elif task_source == "hard":
        suffix = "_hard.jsonl"
        paths = list(dataset_dir.glob("*_hard.jsonl"))
    else:
        raise ValueError(
            f"Unknown task source '{task_source}'. Choose from: main, debug, downsample, hard."
        )

    task_names = sorted({p.name.removesuffix(suffix) for p in paths})
    return [
        task_name for task_name in task_names
        if not _should_skip_default_task(dataset_name, task_name)
    ]


def _reference_task_ids(args: argparse.Namespace) -> set[str] | None:
    if not args.dataset:
        return None

    data_path = Path(args.data_path)
    if args.task:
        task_names = [args.task]
    else:
        task_names = _discover_task_names(data_path, args.dataset, args.split, args.task_source)

    if not task_names:
        return None

    task_ids: set[str] = set()
    for task_name in task_names:
        task_filter = {"task": task_name}
        if args.media_mode != "auto":
            task_filter["media_mode"] = args.media_mode

        env_kwargs = {}
        if not args.no_tool:
            env_kwargs["condition"] = args.condition
            env_kwargs["visual_config"] = args.visual_config

        benchmark_config = BenchmarkConfig(
            data_path=data_path,
            dataset=args.dataset,
            env_id=("SurgAgentGym/SurgAgentGymNoToolEnv-v0" if args.no_tool else ""),
            env_kwargs=env_kwargs,
            task_filter=task_filter,
            max_tasks=args.max_tasks,
            extra={"task_source": args.task_source, "no_tool": bool(args.no_tool)},
        )
        benchmark = build_benchmark(args.benchmark, config=benchmark_config)
        for task in benchmark.load_tasks(split=args.split):
            task_ids.add(str(getattr(task, "id", "")))

    return task_ids


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate an existing SurgAgentGym episodic JSONL")
    p.add_argument("--benchmark", required=True, help="Benchmark class name or import path")
    p.add_argument("--episodic-jsonl", required=True, help="Existing rollout JSONL file to evaluate")
    p.add_argument(
        "--seed-jsonl",
        action="append",
        default=[],
        help="Sampled (different-seed) rollout JSONL for cross-seed consistency; "
             "pass once per seed. Adds the consistency column.",
    )
    p.add_argument("--data-path", default="data", help="Dataset root path")
    p.add_argument("--dataset", default="", help="Dataset name owned by the benchmark")
    p.add_argument("--task", default="", help="Optional task name filter for benchmark snapshot")
    p.add_argument(
        "--task-source",
        default="downsample",
        choices=["debug", "main", "downsample", "hard"],
        help="Which task JSONL source the recorded rollout used",
    )
    p.add_argument(
        "--media-mode",
        default="auto",
        choices=["auto", "image", "video", "both"],
        help="How Cholec80 tasks expose visual inputs",
    )
    p.add_argument("--split", default="test", help="Dataset split represented by the episodic JSONL")
    p.add_argument("--max-tasks", type=int, default=None, help="Optional benchmark snapshot cap")
    p.add_argument("--max-steps", type=int, default=None, help="Optional benchmark snapshot max steps")
    p.add_argument(
        "--condition",
        default="C0",
        choices=["C0", "C1", "C2", "C3", "C4", "C-Full", "C2R"],
        help="Knowledge condition used for the recorded run",
    )
    p.add_argument(
        "--visual-config",
        default="V1",
        choices=["V0", "V1", "V2", "V3"],
        help="Visual backend configuration used for the recorded run",
    )
    p.add_argument(
        "--no-tool",
        action="store_true",
        help="Recorded run used the no-tool baseline environment",
    )
    p.add_argument(
        "--eval-output-root",
        default="",
        help="Optional root directory for evaluation outputs. Defaults to eval_results_hard for hard task source.",
    )
    return p.parse_args()


def _load_seed_predictions(seed_paths: list[str]) -> dict[str, list]:
    """Map ``task_id -> [pred_seed1, pred_seed2, ...]`` across seed rollouts."""
    seed_preds: dict[str, list] = {}
    for path in seed_paths:
        for record in BatchRunner._load_existing(Path(path)):
            md = record.metadata if isinstance(record.metadata, dict) else {}
            seed_preds.setdefault(str(record.task_id), []).append(md.get("prediction"))
    return seed_preds


def main():
    args = parse_args()

    episodic_path = Path(args.episodic_jsonl)
    results = BatchRunner._load_existing(episodic_path)
    reference_task_ids = _reference_task_ids(args)
    if reference_task_ids is not None:
        original_count = len(results)
        results = [record for record in results if str(record.task_id) in reference_task_ids]
        print(
            "Filtered evaluation records by "
            f"{args.task_source} task IDs: kept {len(results)}/{original_count}"
        )
        if not results:
            raise ValueError(
                "No episodic records remain after filtering by "
                f"{args.task_source} task IDs for dataset={args.dataset!r}."
            )

    task_filter = {}
    if args.task:
        task_filter["task"] = args.task
    if args.media_mode != "auto":
        task_filter["media_mode"] = args.media_mode

    env_kwargs = {}
    if not args.no_tool:
        env_kwargs["condition"] = args.condition
        env_kwargs["visual_config"] = args.visual_config

    benchmark_config = BenchmarkConfig(
        data_path=Path(args.data_path),
        dataset=args.dataset,
        env_id=("SurgAgentGym/SurgAgentGymNoToolEnv-v0" if args.no_tool else ""),
        env_kwargs=env_kwargs,
        task_filter=task_filter,
        max_tasks=args.max_tasks,
        extra={"task_source": args.task_source, "no_tool": bool(args.no_tool)},
    )

    benchmark = build_benchmark(args.benchmark, config=benchmark_config)
    benchmark_snapshot = benchmark.config.to_snapshot_dict(
        split=args.split,
        max_steps=args.max_steps,
    )
    seed_predictions = _load_seed_predictions(args.seed_jsonl) if args.seed_jsonl else None
    metrics = benchmark.evaluate(
        results,
        episodic_jsonl=episodic_path,
        benchmark_config=benchmark_snapshot,
        seed_predictions=seed_predictions,
    )

    eval_output_root = Path(args.eval_output_root) if args.eval_output_root else None
    if eval_output_root is None and args.task_source == "hard":
        eval_output_root = Path("eval_results_hard")
    eval_json, eval_csv = _relocate_eval_outputs(episodic_path, output_root=eval_output_root)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<25} {v:.4f}")
        else:
            print(f"  {k:<25} {v}")
    print("=" * 60)
    print(f"\nEpisodic JSONL    → {episodic_path}")
    print(f"Evaluation JSON   → {eval_json}")
    print(f"Evaluation CSV    → {eval_csv}")


if __name__ == "__main__":
    main()
