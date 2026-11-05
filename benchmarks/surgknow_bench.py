"""
SurgKnowBench – the primary SurgAgentGym benchmark.

Evaluates agents on surgical knowledge Q&A tasks using the
:class:`~envs.surgknow.env.SurgAgentGymEnv` environment.

Usage
-----
::

    from benchmarks.surgknow_bench import SurgKnowBench
    from surgagent.agents import OpenAIAgent
    from surgagent.runners.batch import BatchRunner

    benchmark = SurgKnowBench()
    env = benchmark.make_env()
    agent = OpenAIAgent(config={"model": "gpt-4o"})

    runner = BatchRunner(env=env, agent=agent)
    tasks = benchmark.load_tasks(split="test")
    results = runner.run(tasks=tasks, output_path="results/surgknow.jsonl")

    metrics = benchmark.evaluate(results)
    print(metrics)
    # overall: total_tasks + datasets[…].by_task counts; top-level keys per model
"""

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmarks.evaluator import dispatch_task_metrics
from benchmarks.metrics import compute_consistency_metrics, compute_uncertainty_metrics
from benchmarks.grounding_normalization import (
    CLAUDE_PIXEL_RESIZED,
    QWEN_PIXEL_RESIZED,
    build_task_media_index,
    record_has_qwen_convention,
    rewrite_predictions_for_qwen_grounding,
)

from surgagent.benchmark.base import BaseBenchmark, BenchmarkConfig, TaskInstance
from surgagent.utils.logging import get_logger
from surgagent.datasets import (
    load_cholec80_tasks,
    load_cholect50_tasks,
    load_tasks_from_jsonl,
)

logger = get_logger(__name__)


def _snapshot_json_cell(d: dict[str, Any] | None) -> str:
    """Single CSV cell: stable JSON text, or empty when unknown."""
    if d is None:
        return ""
    return json.dumps(d, sort_keys=True, ensure_ascii=False, default=str)


def _enrich_benchmark_snapshot_with_computed_metrics(
    snap: dict[str, Any] | None,
    eval_out: dict[str, Any],
) -> dict[str, Any] | None:
    """Add per-task and global metric keys actually present in ``evaluate`` output."""
    if snap is None:
        return None
    merged = dict(snap)
    merged.pop("metrics", None)
    by_task: dict[str, set[str]] = {}
    all_keys: set[str] = set()
    for key, block in eval_out.items():
        if key == "overall" or not isinstance(block, dict):
            continue
        datasets = block.get("datasets")
        if not isinstance(datasets, dict):
            continue
        for _ds_name, ds_val in datasets.items():
            if not isinstance(ds_val, dict):
                continue
            tasks = ds_val.get("tasks", {})
            if not isinstance(tasks, dict):
                continue
            for task_name, cell in tasks.items():
                if not isinstance(cell, dict):
                    continue
                m = cell.get("metrics")
                if isinstance(m, dict):
                    names = set(m.keys())
                    by_task.setdefault(str(task_name), set()).update(names)
                    all_keys.update(names)
    merged["task_specific_metrics"] = {t: sorted(by_task[t]) for t in sorted(by_task.keys())}
    merged["metrics_computed"] = sorted(all_keys)
    return merged


def _infer_agent_env_from_results(
    results: list[Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Use first episode metadata when caller did not pass run-level snapshots."""
    if not results:
        return None, None
    r0 = results[0]
    if hasattr(r0, "metadata"):
        meta = getattr(r0, "metadata", None)
    elif isinstance(r0, dict):
        meta = r0.get("metadata")
    else:
        return None, None
    if not isinstance(meta, dict):
        return None, None
    a = meta.get("agent_config")
    e = meta.get("env_config")
    a_out = a if isinstance(a, dict) else None
    e_out = e if isinstance(e, dict) else None
    return a_out, e_out


# Hard-coded mini dataset – replace with JSONL loading once the full
# SurgKnow-Bench dataset is available (see ROADMAP.md §3).
_TASKS: dict[str, list[dict]] = {
    "train": [
        {"id": "train-0", "goal": "What is laparoscopy?", "answer": "minimally invasive", "difficulty": "easy", "category": "technique"},
        {"id": "train-1", "goal": "What is a trocar?", "answer": "trocar", "difficulty": "easy", "category": "instruments"},
        {"id": "train-2", "goal": "Describe pneumoperitoneum.", "answer": "CO2", "difficulty": "medium", "category": "technique"},
    ],
    "test": [
        {"id": "test-0", "goal": "What is cholecystectomy?", "answer": "gallbladder", "difficulty": "easy", "category": "procedure"},
        {"id": "test-1", "goal": "Name an example of a robotic surgery system.", "answer": "da Vinci", "difficulty": "easy", "category": "robotics"},
        {"id": "test-2", "goal": "What is haptic feedback in surgery?", "answer": "tactile", "difficulty": "medium", "category": "robotics"},
        {"id": "test-3", "goal": "What is pneumoperitoneum?", "answer": "CO2", "difficulty": "medium", "category": "technique"},
    ],
}

def _row_metadata(record: Any) -> dict[str, Any]:
    md = record.get("metadata") or {}
    return md if isinstance(md, dict) else {}


def _raw_prediction_answer_pairs(records: list[Any]) -> tuple[list[Any], list[Any]]:
    """Align ``metadata.prediction`` with ``metadata.ground_truth`` (skip rows without GT).

    When ``prediction`` is missing (None), it is kept as None so that downstream
    metrics can normalise it properly (e.g. ``parse_label_set(None) → set()``).
    Rows where GT is None are skipped entirely (no ground truth to evaluate against).
    """
    preds: list[Any] = []
    gts: list[Any] = []
    for r in records:
        md = _row_metadata(r)
        gt = md.get("ground_truth")
        if gt is None:
            continue
        # Keep prediction as-is (including None) — metrics normalize downstream
        preds.append(md.get("prediction"))
        gts.append(gt)
    return preds, gts


def _round_json_numbers(value: Any, ndigits: int = 4) -> Any:
    if isinstance(value, float):
        return round(value, ndigits)
    if isinstance(value, dict):
        return {k: _round_json_numbers(v, ndigits) for k, v in value.items()}
    if isinstance(value, list):
        return [_round_json_numbers(v, ndigits) for v in value]
    return value


def _compact_task_row(tm: dict[str, Any]) -> dict[str, Any]:
    """Drop verbose per-class dicts; shorten ``n_scored`` → ``n``; round floats."""
    trimmed = {k: v for k, v in tm.items() if not str(k).startswith("per_class_")}
    renamed: dict[str, Any] = {}
    for k, v in trimmed.items():
        nk = "n" if k == "n_scored" else k
        renamed[nk] = v
    return _round_json_numbers(renamed)


def _build_overall_coverage(rows: list[Any]) -> dict[str, Any]:
    """Run-wide counts only: ``total_tasks`` + per-dataset episode / task-type breakdown."""
    ds_task_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        md = _row_metadata(r)
        ds = str(md.get("dataset") or md.get("procedure") or "unknown")
        task = str(md.get("task") or "unknown")
        ds_task_counts[ds][task] += 1
    return {
        "total_tasks": len(rows),
        "datasets": {
            ds: {
                "n_episodes": sum(ds_task_counts[ds].values()),
                "n_task_types": len(ds_task_counts[ds]),
                "by_task": dict(sorted(ds_task_counts[ds].items())),
            }
            for ds in sorted(ds_task_counts.keys())
        },
    }


def _task_level_for_records(records: list[Any]) -> str | list[str]:
    levels: list[str] = []
    for r in records:
        md = _row_metadata(r)
        levels.append(str(md.get("task_level") or md.get("level") or "unknown"))
    uniq = sorted(set(levels))
    return uniq[0] if len(uniq) == 1 else uniq


def _record_usage(record: Any) -> dict[str, float]:
    usage = record.get("usage", {}) if isinstance(record, dict) else getattr(record, "usage", {})
    return usage if isinstance(usage, dict) else {}


def _record_cost(record: Any) -> dict[str, float]:
    cost = record.get("cost", {}) if isinstance(record, dict) else getattr(record, "cost", {})
    return cost if isinstance(cost, dict) else {}


def _usage_cost_summary(records: list[Any]) -> dict[str, Any]:
    n = len(records)
    prompt_tokens = sum(int(_record_usage(r).get("prompt_tokens", 0) or 0) for r in records)
    completion_tokens = sum(int(_record_usage(r).get("completion_tokens", 0) or 0) for r in records)
    total_tokens = sum(int(_record_usage(r).get("total_tokens", 0) or 0) for r in records)
    prompt_cost = sum(float(_record_cost(r).get("prompt_cost_usd", 0.0) or 0.0) for r in records)
    completion_cost = sum(float(_record_cost(r).get("completion_cost_usd", 0.0) or 0.0) for r in records)
    total_cost = sum(float(_record_cost(r).get("total_cost_usd", 0.0) or 0.0) for r in records)
    summary = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "prompt_cost_usd": round(prompt_cost, 6),
        "completion_cost_usd": round(completion_cost, 6),
        "total_cost_usd": round(total_cost, 6),
    }
    if n > 0:
        summary.update({
            "avg_prompt_tokens": round(prompt_tokens / n, 2),
            "avg_completion_tokens": round(completion_tokens / n, 2),
            "avg_total_tokens": round(total_tokens / n, 2),
            "avg_total_cost_usd": round(total_cost / n, 6),
        })
    return summary


def _build_by_model_output(
    rows: list[Any],
    seed_predictions: dict[str, list[Any]] | None = None,
    no_tool: bool = False,
) -> dict[str, Any]:
    """``model`` → ``dataset`` → ``tasks[task_name]`` with ``task_level`` + ``metrics``."""
    triple: dict[str, dict[str, dict[str, list[Any]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for r in rows:
        md = _row_metadata(r)
        model = str(md.get("model") or "unknown")
        dataset = str(md.get("dataset") or md.get("procedure") or "unknown")
        task = str(md.get("task") or "unknown")
        triple[model][dataset][task].append(r)

    per_model: dict[str, Any] = {}
    for model in sorted(triple.keys()):
        ds_block: dict[str, Any] = {}
        for ds in sorted(triple[model].keys()):
            tasks_out: dict[str, Any] = {}
            for tname in sorted(triple[model][ds].keys()):
                recs = triple[model][ds][tname]
                entry: dict[str, Any] = {
                    "task_level": _task_level_for_records(recs),
                    "n": len(recs),
                }
                preds, gts = _raw_prediction_answer_pairs(recs)
                tm = dict(dispatch_task_metrics(tname, preds, gts))
                # Agent uncertainty + cross-seed consistency are computed for the
                # NO-TOOL single-shot setting ONLY. Multi-step tool-calling UQ is a
                # separate, harder problem (per-step aggregation / attribution) and
                # is intentionally excluded so the two settings stay fully isolated.
                # (Also a no-op without captured logprobs / seed rollouts.)
                if no_tool:
                    tm.update(compute_uncertainty_metrics(recs))
                    tm.update(compute_consistency_metrics(recs, seed_predictions, task_name=tname))
                if tm:
                    entry["metrics"] = _compact_task_row(tm)
                tasks_out[tname] = entry
            ds_block[ds] = {"tasks": tasks_out}
        per_model[model] = {"datasets": ds_block}
    return per_model


def _normalize_eval_snapshot(
    metrics: dict[str, Any],
    benchmark_config: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Make aggregate eval outputs easier to interpret.

    Two small cleanups are helpful for multi-task, dataset-level runs:

    1. When one JSONL aggregates multiple tasks, carrying a single
       ``benchmark_config.task_filter.task`` is misleading because it usually
       reflects only the last task executed.
    2. Some loaders normalize dataset ids in task metadata (for example
       ``cataract-101`` -> ``cataract101``). For eval summaries we prefer the
       user-facing dataset name from ``benchmark_config`` when the run covers a
       single dataset.
    """
    normalized_metrics = dict(metrics)
    normalized_benchmark_config = (
        dict(benchmark_config) if benchmark_config is not None else None
    )

    overall = normalized_metrics.get("overall")
    datasets_block = overall.get("datasets", {}) if isinstance(overall, dict) else {}
    dataset_names = [
        str(name) for name in datasets_block.keys()
        if isinstance(name, str)
    ]

    all_tasks: list[str] = sorted({
        str(task_name)
        for ds_val in datasets_block.values()
        if isinstance(ds_val, dict)
        for task_name in dict(ds_val.get("by_task", {})).keys()
    })

    if normalized_benchmark_config is not None:
        task_filter = normalized_benchmark_config.get("task_filter")
        if isinstance(task_filter, dict) and len(task_filter) > 1:
            task_filter = dict(task_filter)
        if isinstance(task_filter, dict) and "task" in task_filter:
            has_multiple_tasks = any(
                isinstance(ds_val, dict) and int(ds_val.get("n_task_types", 0)) > 1
                for ds_val in datasets_block.values()
            )
            if has_multiple_tasks:
                task_filter = dict(task_filter)
                task_filter["tasks"] = all_tasks
                normalized_benchmark_config["task_filter"] = task_filter

    target_dataset = None
    if (
        normalized_benchmark_config is not None
        and len(dataset_names) == 1
        and normalized_benchmark_config.get("dataset")
    ):
        configured_dataset = str(normalized_benchmark_config["dataset"])
        if configured_dataset != dataset_names[0]:
            target_dataset = configured_dataset

    if target_dataset is None:
        return normalized_metrics, normalized_benchmark_config

    source_dataset = dataset_names[0]
    overall_copy = dict(overall)
    overall_datasets = dict(datasets_block)
    overall_datasets[target_dataset] = overall_datasets.pop(source_dataset)
    overall_copy["datasets"] = overall_datasets
    normalized_metrics["overall"] = overall_copy

    for model_key, block in list(normalized_metrics.items()):
        if model_key == "overall" or not isinstance(block, dict):
            continue
        datasets = block.get("datasets")
        if not isinstance(datasets, dict) or source_dataset not in datasets:
            continue
        block_copy = dict(block)
        datasets_copy = dict(datasets)
        datasets_copy[target_dataset] = datasets_copy.pop(source_dataset)
        block_copy["datasets"] = datasets_copy
        normalized_metrics[model_key] = block_copy

    return normalized_metrics, normalized_benchmark_config


def flatten_evaluate_scalars(metrics: dict[str, Any]) -> dict[str, float | int]:
    """Overall run scalars for logging (episode count only from ``overall``)."""
    if not metrics or "overall" not in metrics:
        return {}
    o = metrics["overall"]
    n = int(o.get("total_tasks", o.get("n", 0)))
    return {
        "n_tasks": n,
        "mean_steps": float(o.get("mean_steps", 0.0)),
        "mean_reward": float(o.get("mean_reward", 0.0)),
    }


def flatten_surgknow_metrics_to_csv_rows(
    metrics: dict[str, Any],
    *,
    benchmark_config_json: str = "",
    agent_config_json: str = "",
    env_config_json: str = "",
) -> list[dict[str, Any]]:
    """One row per (model, dataset, task) cell; task metrics become columns.

    The three ``*_json`` strings are repeated on every row so a CSV from one run
    is self-describing when diffed against another file (no external join).
    """
    rows: list[dict[str, Any]] = []
    for model_key, block in metrics.items():
        if model_key == "overall" or not isinstance(block, dict):
            continue
        datasets = block.get("datasets")
        if not isinstance(datasets, dict):
            continue
        for ds_name, ds_val in datasets.items():
            if not isinstance(ds_val, dict):
                continue
            tasks = ds_val.get("tasks", {})
            if not isinstance(tasks, dict):
                continue
            for task_name, cell in tasks.items():
                if not isinstance(cell, dict):
                    continue
                tl = cell.get("task_level", "")
                if isinstance(tl, list):
                    tl_str = ";".join(str(x) for x in tl)
                else:
                    tl_str = str(tl) if tl is not None else ""
                row: dict[str, Any] = {
                    "model": model_key,
                    "dataset": ds_name,
                    "task": task_name,
                    "task_level": tl_str,
                    "n_episodes": cell.get("n", ""),
                    "benchmark_config_json": benchmark_config_json,
                    "agent_config_json": agent_config_json,
                    "env_config_json": env_config_json,
                }
                m = cell.get("metrics")
                if isinstance(m, dict):
                    for mk, mv in m.items():
                        row[mk] = mv
                rows.append(row)
    return rows


def write_surgknow_eval_csv(
    episodic_jsonl: str | Path,
    metrics: dict[str, Any],
    *,
    benchmark_config: dict[str, Any] | None = None,
    agent_config: dict[str, Any] | None = None,
    env_config: dict[str, Any] | None = None,
) -> Path:
    """Write ``<stem>_eval.csv`` next to the episodic JSONL (tabular metrics for spreadsheets)."""
    p = Path(episodic_jsonl)
    out = p.with_name(f"{p.stem}_eval.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    bc_j = _snapshot_json_cell(benchmark_config)
    ag_j = _snapshot_json_cell(agent_config)
    ev_j = _snapshot_json_cell(env_config)
    rows = flatten_surgknow_metrics_to_csv_rows(
        metrics,
        benchmark_config_json=bc_j,
        agent_config_json=ag_j,
        env_config_json=ev_j,
    )
    # ``model`` last column (common ask for spreadsheet layouts).
    config_cols = ["benchmark_config_json", "agent_config_json", "env_config_json"]
    prefix = ["dataset", "task", "task_level", "n_episodes"] + config_cols
    if not rows:
        fieldnames = prefix + ["model"]
        with out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
        return out
    extras = sorted({k for r in rows for k in r if k not in prefix and k != "model"})
    fieldnames = prefix + extras + ["model"]
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    return out


class SurgKnowBench(BaseBenchmark):
    """SurgKnow-Bench: surgical knowledge Q&A benchmark.

    Evaluates agent performance on procedural and conceptual surgical
    knowledge tasks.  Tasks are stratified by difficulty and category
    to support condition-based analysis.
    """

    name = "SurgKnowBench-v1"

    def __init__(self, config: BenchmarkConfig | None = None) -> None:
        cfg = BenchmarkConfig(
            data_path=Path("data"),
            dataset="surgknow",
            env_id="SurgAgentGym/SurgAgentGymEnv-v0",
            max_steps=10,
            splits=["train", "test"],
            metrics=["accuracy", "mean_steps", "mean_reward"],
        )
        if config is not None:
            defaults = BenchmarkConfig()
            if config.data_path != defaults.data_path:
                cfg.data_path = config.data_path
            if config.dataset:
                cfg.dataset = config.dataset
            if config.dataset_version:
                cfg.dataset_version = config.dataset_version
            if config.task_filter:
                cfg.task_filter = dict(config.task_filter)
            if config.max_tasks is not None:
                cfg.max_tasks = config.max_tasks
            if config.env_id:
                cfg.env_id = config.env_id
            if config.env_kwargs:
                cfg.env_kwargs.update(config.env_kwargs)
            if config.max_steps != defaults.max_steps:
                cfg.max_steps = config.max_steps
            if config.splits != defaults.splits:
                cfg.splits = list(config.splits)
            if config.metrics != defaults.metrics:
                cfg.metrics = list(config.metrics)
            if config.extra:
                cfg.extra.update(config.extra)
        super().__init__(cfg)

    def _load_tasks_for_task_name(
        self,
        task_name: str,
        split: str = "test",
    ) -> list[TaskInstance]:
        """Load a specific task for the given split.

        Eval rewrites localization boxes after loading a dataset-wide episodic
        JSONL, so it must be able to look up media for the actual task stored in
        each record rather than silently defaulting to ``tool_detection``.
        """
        dataset = self.config.dataset
        ## root/SurgAgentGym/data if run at root/SurgAgentGym/
        data_path = Path(self.config.data_path)

        # build dataset-task-split-specific jsonl path
        # jsonl_path: {data_path}/{dataset}/{split}/{task}.jsonl
        # e.g. data/cholect50/val/tool_detection.jsonl
        jsonl_path = data_path / dataset / split / f"{task_name}.jsonl"
        debug_jsonl_path = data_path / dataset / split / f"{task_name}_debug.jsonl"
        downsample_jsonl_path = data_path / dataset / split / f"{task_name}_downsample.jsonl"
        hard_jsonl_path = data_path / dataset / split / f"{task_name}_hard.jsonl"
        task_source = str(self.config.extra.get("task_source", "downsample")).lower()
        if task_source == "main":
            selected_jsonl = jsonl_path if jsonl_path.exists() else None
        elif task_source == "debug":
            selected_jsonl = debug_jsonl_path if debug_jsonl_path.exists() else None
        elif task_source == "downsample":
            selected_jsonl = downsample_jsonl_path if downsample_jsonl_path.exists() else None
        elif task_source == "hard":
            selected_jsonl = hard_jsonl_path if hard_jsonl_path.exists() else None
        else:
            raise ValueError(
                f"Unknown task source '{task_source}'. Choose from: "
                "main, debug, downsample, hard."
            )
        if selected_jsonl is not None:
            media_base = self.config.extra.get("media_base")
            return load_tasks_from_jsonl(
                data_root=data_path,
                dataset=dataset,
                task=task_name,
                split=split,
                max_tasks=self.config.max_tasks,
                media_base=media_base,
                jsonl_path=selected_jsonl,
            )
        if task_source == "main":
            raise FileNotFoundError(
                f"Requested main task source but did not find {jsonl_path}."
            )
        if task_source == "debug":
            raise FileNotFoundError(
                f"Requested debug task source but did not find {debug_jsonl_path}."
            )
        if task_source == "downsample":
            raise FileNotFoundError(
                f"Requested downsample task source but did not find {downsample_jsonl_path}."
            )
        if task_source == "hard":
            raise FileNotFoundError(
                f"Requested hard task source but did not find {hard_jsonl_path}."
            )

        # 2. Fall back to dataset-specific loaders
        if dataset == "cholec80":
            media_mode = str(self.config.task_filter.get("media_mode", "auto"))
            return load_cholec80_tasks(
                data_root=self._resolve_dataset_root("cholec80"),
                split=split,
                task=task_name,
                max_tasks=self.config.max_tasks,
                media_mode=media_mode,
            )

        if self.config.dataset == "cholect50":
            media_mode = str(self.config.task_filter.get("media_mode", "auto"))
            return load_cholect50_tasks(
                data_root=self._resolve_dataset_root("cholect50"),
                split=split,
                task=task_name,
                max_tasks=self.config.max_tasks,
                media_mode=media_mode,
            )

        if split not in _TASKS:
            raise ValueError(f"Unknown split '{split}'. Available: {list(_TASKS)}")
        return [
            TaskInstance(
                id=r["id"],
                data=r,
                metadata={
                    "difficulty": r.get("difficulty", "unknown"),
                    "category": r.get("category", "unknown"),
                },
            )
            for r in _TASKS[split]
        ]

    def load_tasks(self, split: str = "test") -> list[TaskInstance]:
        """Return task instances for the given split.

        Prefer unified JSONL format: {data_path}/{dataset}/{split}/{task}.jsonl
        Fall back to dataset-specific loaders if not found.
        """
        task_name = str(self.config.task_filter.get("task", "tool_detection"))
        return self._load_tasks_for_task_name(task_name=task_name, split=split)

    def _resolve_dataset_root(self, dataset_name: str) -> Path:
        root = self.config.data_path
        if root.name == dataset_name:
            return root
        candidate = root / dataset_name
        if candidate.exists():
            return candidate
        return root

    def evaluate(
        self,
        results: list[Any],
        *,
        episodic_jsonl: str | Path | None = None,
        benchmark_config: dict[str, Any] | None = None,
        agent_config: dict[str, Any] | None = None,
        env_config: dict[str, Any] | None = None,
        seed_predictions: dict[str, list[Any]] | None = None,
    ) -> dict[str, Any]:
        """Aggregate metrics.

        * ``overall`` — ``total_tasks`` and ``datasets[dataset]`` with ``n_episodes``,
          ``n_task_types``, and ``by_task`` name→count.
        * One top-level key per ``metadata["model"]``: ``datasets[dataset].tasks[name]``
          with ``task_level``, ``n`` (episodes in that cell), and compact ``metrics``.

        Accepts :class:`~surgagent.core.schema.EpisodeRecord` or legacy dicts.
        For flat overall scalars use :func:`flatten_evaluate_scalars`.

        If ``episodic_jsonl`` is set, writes ``<stem>_eval.json`` and ``<stem>_eval.csv``
        beside that path. The JSON file places ``overall`` and per-model blocks at the
        top level (no ``"metrics"`` wrapper).

        ``benchmark_config`` should come from the experiment driver (e.g. ``run_batch``).
        ``agent_config`` / ``env_config`` default to the first result's ``metadata`` when
        omitted so ad-hoc evaluation stays traceable.

        When ``benchmark_config`` is set and there are results, the written snapshot is
        enriched with ``task_specific_metrics`` and ``metrics_computed`` derived from this
        evaluation. The declarative ``metrics`` list from config is omitted from the
        written snapshot because ``task_specific_metrics`` supersedes it.
        """
        inferred_a, inferred_e = _infer_agent_env_from_results(results)
        if agent_config is None:
            agent_config = inferred_a
        if env_config is None:
            env_config = inferred_e

        if not results:
            if episodic_jsonl is not None:
                file_metrics: dict[str, Any] = {"overall": _build_overall_coverage([])}
                file_metrics, normalized_benchmark_config = _normalize_eval_snapshot(
                    file_metrics,
                    benchmark_config,
                )
                bench_for_disk = _enrich_benchmark_snapshot_with_computed_metrics(
                    normalized_benchmark_config,
                    file_metrics,
                )
                path = BaseBenchmark.write_evaluation_next_to_episodic(
                    episodic_jsonl,
                    file_metrics,
                    benchmark_config=bench_for_disk,
                    agent_config=agent_config,
                    env_config=env_config,
                )
                logger.info("Evaluation summary written to %s", path)
                csv_path = write_surgknow_eval_csv(
                    episodic_jsonl,
                    file_metrics,
                    benchmark_config=bench_for_disk,
                    agent_config=agent_config,
                    env_config=env_config,
                )
                logger.info("Evaluation CSV written to %s", csv_path)
            return {}
        rows: list[Any] = list(results)
        # Qwen3-VL native grounding (Mode A) emits pixel-space boxes relative
        # to ``smart_resize``. Detect those records via
        # ``metadata.agent_config.bbox_convention`` and rewrite their
        # ``prediction`` to the standard ``{instrument, x1, y1, w, h}`` [0,1]
        # schema before the metric dispatch — this keeps ``compute_localization_metrics``
        # (and any future localization metric) model-agnostic.
        if any(record_has_qwen_convention(r) for r in rows):
            split = "test"
            # Prefer the split recorded on the actual episodic results. This
            # keeps ad-hoc evals correct even when the benchmark config did not
            # stash the CLI ``--split`` inside ``task_filter``.
            split_values = {
                str((r.get("metadata") or {}).get("split")).strip()
                for r in rows
                if isinstance((r.get("metadata") or {}).get("split"), str)
                and str((r.get("metadata") or {}).get("split")).strip()
            }
            if len(split_values) == 1:
                split = next(iter(split_values))
            elif len(split_values) > 1:
                logger.warning(
                    "Qwen grounding: mixed splits in results %s; using %s for media lookup.",
                    sorted(split_values),
                    split,
                )
            else:
                task_filter = getattr(self.config, "task_filter", {}) or {}
                if isinstance(task_filter, dict) and task_filter.get("split"):
                    split = str(task_filter["split"])
                elif getattr(self.config, "splits", None):
                    split = str(self.config.splits[0])
            media_index: dict[str, str] = {}
            grounding_tasks = sorted({
                str((r.get("metadata") or {}).get("task")).strip()
                for r in rows
                if record_has_qwen_convention(r)
                and isinstance((r.get("metadata") or {}).get("task"), str)
                and str((r.get("metadata") or {}).get("task")).strip()
            })
            for task_name in grounding_tasks:
                try:
                    tasks_for_media = self._load_tasks_for_task_name(
                        task_name=task_name,
                        split=split,
                    )
                    media_index.update(build_task_media_index(tasks_for_media))
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Qwen grounding: task lookup for %s/%s failed (%s); "
                        "skipping pixel→[0,1] normalisation for that task.",
                        split, task_name, exc,
                    )
            data_path = getattr(self.config, "data_path", None)
            grounding_diagnostics: dict[str, Any] = {}
            n_rewritten = rewrite_predictions_for_qwen_grounding(
                rows,
                task_media_index=media_index,
                data_path=data_path,
                diagnostics=grounding_diagnostics,
            )
            logger.info(
                "Qwen grounding: normalised %d/%d record predictions from "
                "pixel_resized to [0,1] xywh. diagnostics=%s",
                n_rewritten, len(rows), grounding_diagnostics,
            )
            pixel_candidates = 0
            for convention in (QWEN_PIXEL_RESIZED, CLAUDE_PIXEL_RESIZED):
                pixel_candidates += int(
                    (grounding_diagnostics.get("grounding_candidates_by_convention") or {}).get(convention, 0)
                )
            pixel_rewritten = 0
            for convention in (QWEN_PIXEL_RESIZED, CLAUDE_PIXEL_RESIZED):
                pixel_rewritten += int(
                    (grounding_diagnostics.get("rewritten_by_convention") or {}).get(convention, 0)
                )
            if pixel_candidates > 0 and pixel_rewritten == 0:
                raise RuntimeError(
                    "Qwen grounding normalisation failed for all pixel-resized "
                    f"records. diagnostics={grounding_diagnostics}"
                )
        out = {"overall": _build_overall_coverage(rows)}
        no_tool = bool(self.config.extra.get("no_tool"))
        out.update(_build_by_model_output(rows, seed_predictions, no_tool=no_tool))
        out, normalized_benchmark_config = _normalize_eval_snapshot(out, benchmark_config)
        if episodic_jsonl is not None:
            bench_for_disk = _enrich_benchmark_snapshot_with_computed_metrics(
                normalized_benchmark_config,
                out,
            )
            path = BaseBenchmark.write_evaluation_next_to_episodic(
                episodic_jsonl,
                out,
                benchmark_config=bench_for_disk,
                agent_config=agent_config,
                env_config=env_config,
            )
            logger.info("Evaluation summary written to %s", path)
            csv_path = write_surgknow_eval_csv(
                episodic_jsonl,
                out,
                benchmark_config=bench_for_disk,
                agent_config=agent_config,
                env_config=env_config,
            )
            logger.info("Evaluation CSV written to %s", csv_path)
        return out
