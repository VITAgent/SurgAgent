"""
Base classes for SurgAgentGym benchmarks.

A *benchmark* bundles together:

1. A **dataset** of task instances (loaded from JSONL / CSV / HuggingFace Hub).
2. An **environment configuration** that customises the env for this evaluation
   (e.g., which tools are active, max steps, reward strategy).
3. An **evaluation protocol** (metrics, splits, result aggregation).

Design
------
Subclass :class:`BaseBenchmark` and implement:

* :meth:`load_tasks` – return a list of :class:`TaskInstance` objects.
* :meth:`evaluate` – given a list of result dicts from
  :class:`~surgagent.runners.batch.BatchRunner`, return aggregate metrics.
  Optional kwargs can persist a sidecar ``<stem>_eval.json`` next to the episodic JSONL
  (see :meth:`BaseBenchmark.write_evaluation_next_to_episodic`).

Optionally override :meth:`make_env` to create a specially-configured
environment for this benchmark (e.g., with a subset of tools).

Example
-------
::

    from surgagent.benchmark.base import BaseBenchmark, TaskInstance

    class MySurgBenchmark(BaseBenchmark):
        name = "MySurgBenchmark-v1"

        def load_tasks(self, split="test"):
            raw = load_jsonl(self.config.data_path / f"{split}.jsonl")
            return [TaskInstance(id=r["id"], data=r) for r in raw]

        def evaluate(
            self,
            results,
            *,
            episodic_jsonl=None,
            benchmark_config=None,
            agent_config=None,
            env_config=None,
        ):
            acc = sum(r["reward"] > 0 for r in results) / len(results)
            metrics = {"accuracy": acc}
            if episodic_jsonl is not None:
                BaseBenchmark.write_evaluation_next_to_episodic(
                    episodic_jsonl,
                    metrics,
                    benchmark_config=benchmark_config,
                    agent_config=agent_config,
                    env_config=env_config,
                )
            return metrics
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TaskInstance:
    """A single task to be solved by the agent.

    Attributes
    ----------
    id : str
        Unique identifier.
    data : dict
        Raw task data (question, context, media references, expected answer, etc.).
    metadata : dict
        Optional extra fields (source, difficulty, category, …).
    """

    id: str
    data: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    # Convenience accessors so task.goal, task.answer work in simple cases
    @property
    def goal(self) -> str:
        return self.data.get("goal", self.data.get("question", ""))

    @property
    def answer(self) -> Any:
        return self.data.get("answer", self.data.get("ground_truth"))

    # Multimodal accessors
    @property
    def video_path(self) -> str | None:
        """Path to the associated video file, or ``None`` if text-only."""
        raw = self.data.get("video_path")
        if isinstance(raw, str) and raw:
            return raw
        for item in self.media:
            if item.get("kind") != "video":
                continue
            for key in ("path", "url"):
                value = item.get(key)
                if isinstance(value, str) and value:
                    return value
        return None

    @property
    def media(self) -> list[dict[str, Any]]:
        """Ordered media descriptors attached to the task."""
        raw = self.data.get("media", [])
        if not isinstance(raw, list):
            return []
        return [dict(item) for item in raw if isinstance(item, dict)]

    @property
    def frame_rate(self) -> float:
        """Frames per second to sample when pre-extracting frames (default 1.0)."""
        return float(self.data.get("frame_rate", 1.0))

    @property
    def context(self) -> dict[str, Any]:
        """Structured context dict (procedure type, patient info, etc.)."""
        return self.data.get("context", {})

    def to_payload(self) -> dict[str, Any]:
        """Flatten the task into a dict payload suitable for ``env.reset()``."""
        payload = dict(self.data)
        payload.setdefault("id", self.id)
        if self.metadata:
            payload.setdefault("metadata", dict(self.metadata))
        return payload

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "data": self.data, "metadata": self.metadata}


@dataclass
class BenchmarkConfig:
    """Configuration that customises how a benchmark runs.

    Attributes
    ----------
    data_path : Path
        Root directory (or file) for this benchmark's dataset.
    dataset : str
        Dataset name or dataset root path.
    dataset_version : str
        Human-readable dataset version tag.
    task_filter : dict
        Task-selection/filtering hints owned by the benchmark
        (e.g. ``{"task": "tool_detection"}``).
    max_tasks : int | None
        Optional cap on the number of tasks returned by :meth:`load_tasks`.
    env_id : str
        Registry id of the environment to use.
    env_kwargs : dict
        Extra kwargs forwarded to :func:`~surgagent.core.registry.make`.
    max_steps : int
        Episode step limit (overrides env default when set).
    splits : list[str]
        Dataset splits to evaluate on (e.g., ``["test"]``).
    metrics : list[str]
        Metric names to compute in :meth:`BaseBenchmark.evaluate`.
    extra : dict
        Any additional benchmark-specific config.
    """

    data_path: Path = Path("data")
    dataset: str = ""
    dataset_version: str = ""
    task_filter: dict[str, Any] = field(default_factory=dict)
    max_tasks: int | None = None
    env_id: str = ""
    env_kwargs: dict[str, Any] = field(default_factory=dict)
    max_steps: int = 20
    splits: list[str] = field(default_factory=lambda: ["test"])
    metrics: list[str] = field(default_factory=lambda: ["accuracy"])
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BenchmarkConfig":
        """Load config from a YAML file."""
        try:
            import yaml  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError("pyyaml is required: pip install pyyaml") from exc

        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        raw["data_path"] = Path(raw.get("data_path", "data"))
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BenchmarkConfig":
        d = dict(d)
        if "data_path" in d:
            d["data_path"] = Path(d["data_path"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_snapshot_dict(
        self,
        *,
        split: str | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """JSON-friendly snapshot for experiment-level result files (paths as strings).

        Parameters
        ----------
        split:
            If set, records the split this run evaluated on. The snapshot's ``splits``
            field is set to ``[split]`` so the JSON matches what was actually run (the
            dataclass's ``splits`` list is often a broader default).
        max_steps:
            If set, overrides ``max_steps`` in the snapshot with the effective episode
            limit (e.g. from :class:`~surgagent.runners.batch.BatchRunner` or env).
        """
        snap = asdict(self)
        snap["data_path"] = str(self.data_path)
        if split is not None:
            snap["split"] = split
            snap["splits"] = [split]
        if max_steps is not None:
            snap["max_steps"] = max_steps
        return snap


class BaseBenchmark(ABC):
    """Abstract benchmark base class.

    Parameters
    ----------
    config : BenchmarkConfig
        Benchmark configuration.
    """

    name: str = "BaseBenchmark"

    def __init__(self, config: BenchmarkConfig | None = None) -> None:
        self.config = config or BenchmarkConfig()

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def load_tasks(self, split: str = "test") -> list[TaskInstance]:
        """Load and return task instances for *split*.

        Parameters
        ----------
        split:
            Dataset split name (``"train"``, ``"val"``, ``"test"``).
        """

    @abstractmethod
    def evaluate(
        self,
        results: list[Any],
        *,
        episodic_jsonl: str | Path | None = None,
        benchmark_config: dict[str, Any] | None = None,
        agent_config: dict[str, Any] | None = None,
        env_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute evaluation metrics from runner results.

        Parameters
        ----------
        results:
            List of result dicts returned by
            :meth:`~surgagent.runners.batch.BatchRunner.run`.
        episodic_jsonl:
            If set, write ``<stem>_eval.json`` beside this path (see
            :meth:`write_evaluation_next_to_episodic`).
        benchmark_config, agent_config, env_config:
            Optional experiment-level snapshots embedded in the sidecar JSON / CSV so
            result files are self-describing (see issue #53 discussion).

        Returns
        -------
        dict
            Metric name → value mapping.
        """

    # ------------------------------------------------------------------
    # Optional helpers
    # ------------------------------------------------------------------

    def make_env(self):
        """Create and return the environment for this benchmark.

        Override to apply benchmark-specific environment configuration.
        Default delegates to :func:`~surgagent.core.registry.make`.
        """
        if not self.config.env_id:
            raise ValueError("BenchmarkConfig.env_id must be set.")
        from surgagent.core.registry import make  # noqa: PLC0415
        return make(self.config.env_id, **self.config.env_kwargs)

    # ------------------------------------------------------------------
    # JSONL helpers (shared by many benchmarks)
    # ------------------------------------------------------------------

    @staticmethod
    def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
        """Read a JSONL file and return a list of dicts."""
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    @staticmethod
    def save_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
        """Write records to a JSONL file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, default=str) + "\n")

    @staticmethod
    def write_evaluation_next_to_episodic(
        episodic_jsonl: str | Path,
        metrics: dict[str, Any],
        *,
        benchmark_config: dict[str, Any] | None = None,
        agent_config: dict[str, Any] | None = None,
        env_config: dict[str, Any] | None = None,
    ) -> Path:
        """Write evaluation output next to the episodic JSONL as ``<stem>_eval.json``.

        The ``metrics`` mapping (``overall`` plus one key per model) is merged at the
        top level of the JSON object—there is no enclosing ``"metrics"`` key—alongside
        ``episodic_jsonl`` and optional config snapshots.
        """
        p = Path(episodic_jsonl)
        out = p.with_name(f"{p.stem}_eval.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"episodic_jsonl": str(p)}
        payload.update(metrics)
        if benchmark_config is not None:
            payload["benchmark_config"] = benchmark_config
        if agent_config is not None:
            payload["agent_config"] = agent_config
        if env_config is not None:
            payload["env_config"] = env_config
        with out.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
        return out

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
