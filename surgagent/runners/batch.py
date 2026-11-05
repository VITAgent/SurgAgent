"""
Batch runner: evaluate an agent on a full dataset.

The :class:`BatchRunner` iterates over a list of task instances, runs each
through the environment with the given agent, records the trajectory and
reward, and writes results to a JSONL output file.

Supports optional parallel execution via ``joblib``.

Example
-------
::

    from surgagent.runners.batch import BatchRunner
    from surgagent.agents import OpenAIAgent
    import surgagent

    env = surgagent.make("SurgAgentGym/MyEnv-v0")
    agent = OpenAIAgent(config={"model": "gpt-4o"})
    benchmark = load_my_benchmark()

    runner = BatchRunner(env=env, agent=agent, n_workers=4)
    results = runner.run(tasks=benchmark.tasks, output_path="results/run1.jsonl")
    print(runner.summary(results))
"""

from dataclasses import asdict, is_dataclass
from datetime import datetime
import json
import time
from pathlib import Path
from typing import Any

from surgagent.core.schema import ActionCall, EpisodeRecord, StepRecord, ValidationResult
from surgagent.utils.logging import get_logger

logger = get_logger(__name__)


class BatchRunner:
    """Runs an agent over a list of task instances and collects results.

    Parameters
    ----------
    env:
        A :class:`~surgagent.core.env.SurgEnv` instance.
    agent:
        A :class:`~surgagent.agents.base.BaseAgent` instance.
    max_steps:
        Maximum steps per episode (overrides env default when set).
    n_workers:
        Number of parallel workers.  ``1`` (default) runs sequentially.
        Values > 1 require ``joblib`` to be installed.
    verbose:
        If ``True``, log per-episode progress.
    """

    def __init__(
        self,
        env,
        agent,
        max_steps: int | None = None,
        n_workers: int = 1,
        verbose: bool = True,
    ) -> None:
        self.env = env
        self.agent = agent
        self.max_steps = max_steps
        self.n_workers = n_workers
        self.verbose = verbose
        # Per-run date used to scope on-disk tool artifacts. Date granularity
        # (YYYYMMDD, local time) keeps a day's runs in a single folder; tasks
        # share the same <task_id> subdirectory so repeated runs on the same
        # day overwrite their own artifacts instead of piling up. If finer
        # isolation is needed later, callers can override env.perception_output_dir.
        self._run_timestamp: str = datetime.now().strftime("%Y%m%d")
        # Point the env's artifact root at tmp/artifact/<timestamp>/ so each
        # per-episode directory lives under a dedicated run root. Only set
        # when the env advertises support and the caller has not already
        # overridden the path (honors explicit override).
        if hasattr(self.env, "perception_output_dir") and self.env.perception_output_dir is None:
            # Artifact path always includes a model slug AND a per-run slug so
            # (a) concurrent multi-model sweeps on the same day cannot
            # overwrite each other at the <task_id> level, and (b) repeated
            # runs of the same model/task on the same day with different
            # configs (e.g. MAX_FRAMES=8 vs 32) don't mix artifacts in the
            # same directory — each sbatch / local invocation gets its own
            # run-<slug>/ folder.
            #
            # Slug composition:
            #   PERCEIVE_OUTPUT_DIR (full path) still wins when set. Otherwise
            #   the run slug is jobid + user tag joined by "-", so the
            #   directory name both points at the exact Slurm/PBS/LSF job
            #   (traceable back to logs/*.out) AND carries a human-readable
            #   experiment label. Order within the slug is always jobid first,
            #   tag second, giving a stable prefix when grepping for a job.
            #   Formation examples:
            #     jobid only  → "run-3554872"
            #     tag only    → "run-cvs-mf8-v1"
            #     both        → "run-3554872-cvs-mf8-v1"
            #     neither     → "run-<HHMMSS>"   (local / interactive)
            import os as _os  # noqa: PLC0415
            import re as _re  # noqa: PLC0415
            override = _os.environ.get("PERCEIVE_OUTPUT_DIR")
            if override:
                self.env.perception_output_dir = Path(override)
            else:
                agent_cfg = getattr(self.agent, "config", {}) or {}
                model_id = str(agent_cfg.get("model", "unknown-model"))
                model_slug = _re.sub(r"[^a-z0-9_.-]+", "_", model_id.lower()).strip("_") or "unknown-model"
                job_id = (
                    _os.environ.get("SLURM_JOB_ID")
                    or _os.environ.get("PBS_JOBID")
                    or _os.environ.get("LSB_JOBID")
                )
                tag = _os.environ.get("SURGAGENT_RUN_TAG")
                parts = [p for p in (job_id, tag) if p]
                run_slug = "-".join(parts) if parts else datetime.now().strftime("%H%M%S")
                run_slug = _re.sub(r"[^a-z0-9_.-]+", "_", run_slug.lower()).strip("_") or "run"
                self.env.perception_output_dir = (
                    Path("tmp") / "artifact" / self._run_timestamp / model_slug / f"run-{run_slug}"
                )

        # Propagate the active contract's ``PERCEIVE_BBOX_CONVENTION`` (plus
        # Qwen's ``SMART_RESIZE_FACTOR`` and Claude's ``CLAUDE_MAX_LONG_EDGE``)
        # onto the env so PerceiveTool can emit proposal bboxes in the same
        # coord frame the agent outputs natively. Non-grounding contracts
        # leave the env's defaults in place (``normalized_01``, legacy shape).
        contract = getattr(self.agent, "_contract", None)
        perceive_convention = getattr(contract, "PERCEIVE_BBOX_CONVENTION", None)
        if isinstance(perceive_convention, str) and perceive_convention:
            if hasattr(self.env, "perceive_bbox_convention"):
                self.env.perceive_bbox_convention = perceive_convention
            factor = getattr(contract, "SMART_RESIZE_FACTOR", None)
            if isinstance(factor, int) and factor > 0 and hasattr(
                self.env, "perceive_smart_resize_factor"
            ):
                self.env.perceive_smart_resize_factor = factor
            max_long_edge = getattr(contract, "CLAUDE_MAX_LONG_EDGE", None)
            if isinstance(max_long_edge, int) and max_long_edge > 0 and hasattr(
                self.env, "perceive_claude_max_long_edge"
            ):
                self.env.perceive_claude_max_long_edge = max_long_edge

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        tasks: list[Any],
        output_path: str | Path | None = None,
    ) -> list[EpisodeRecord]:
        """Evaluate the agent on all tasks.

        Parameters
        ----------
        tasks:
            List of task instances (dicts, dataclass objects, etc.) passed to
            the environment via ``env.reset(options={"task": task})``.
        output_path:
            If provided, write results to this JSONL file (one JSON object per
            line, one line per task).

        Returns
        -------
        list[EpisodeRecord]
            One :class:`~surgagent.core.schema.EpisodeRecord` per task.
            Each record also supports legacy dict-style access
            (``record["reward"]``, ``record["steps"]``, etc.) for
            backward compatibility with existing benchmark code.
        """
        output_file = Path(output_path) if output_path is not None else None
        completed_records: list[EpisodeRecord] = []
        completed_task_ids: set[str] = set()

        if output_file is not None:
            # Resume from the existing JSONL file when present. This keeps long
            # benchmark runs restartable after a crash or manual interruption.
            completed_records = self._load_existing(output_file)
            completed_task_ids = {
                str(record.task_id) for record in completed_records
            }

        pending_items = [
            (idx, task) for idx, task in enumerate(tasks)
            if str(self._task_id_for(task, idx)) not in completed_task_ids
        ]

        if self.verbose and completed_records:
            logger.info(
                "Resuming batch run from %s with %d completed episode(s); %d task(s) remaining.",
                output_file,
                len(completed_records),
                len(pending_items),
            )

        if self.n_workers > 1:
            new_results = self._run_parallel(
                pending_items,
                output_file=output_file,
                existing_count=len(completed_records),
                total_count=len(completed_records) + len(pending_items),
                task_completed_count=len(tasks) - len(pending_items),
                task_total_count=len(tasks),
            )
        else:
            new_results = self._run_sequential(
                pending_items,
                output_file=output_file,
                existing_count=len(completed_records),
                total_count=len(completed_records) + len(pending_items),
                task_completed_count=len(tasks) - len(pending_items),
                task_total_count=len(tasks),
            )

        return completed_records + new_results

    @staticmethod
    def summary(results: list[EpisodeRecord]) -> dict[str, Any]:
        """Compute aggregate statistics over a list of episode records.

        Returns a dict with keys: ``n_tasks``, ``n_success``, ``success_rate``,
        ``mean_steps``, ``mean_reward``.
        """
        n = len(results)
        if n == 0:
            return {}
        n_success = sum(1 for r in results if r.success)
        return {
            "n_tasks": n,
            "n_success": n_success,
            "success_rate": n_success / n,
            "mean_steps": sum(r.n_steps for r in results) / n,
            "mean_reward": sum(r.total_reward for r in results) / n,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run_sequential(
        self,
        tasks: list[tuple[int, Any]],
        output_file: Path | None = None,
        existing_count: int = 0,
        total_count: int | None = None,
        task_completed_count: int = 0,
        task_total_count: int | None = None,
    ) -> list[EpisodeRecord]:
        results = []
        for progress_idx, (task_idx, task) in enumerate(tasks):
            result = self._run_one(task, task_idx)
            result.metadata.update(self._build_episodic_metadata(task, result.steps))
            results.append(result)
            if output_file is not None:
                self._append_record(output_file, result)
            if self.verbose:
                task_current = task_completed_count + progress_idx + 1
                overall_current = existing_count + progress_idx + 1
                logger.info(
                    "[task %d/%d | output %d/%d] task_id=%s reward=%.3f steps=%d",
                    task_current,
                    task_total_count if task_total_count is not None else (task_completed_count + len(tasks)),
                    overall_current,
                    total_count if total_count is not None else (existing_count + len(tasks)),
                    result.task_id,
                    result.total_reward,
                    result.n_steps,
                )
        return results

    def _run_parallel(
        self,
        tasks: list[tuple[int, Any]],
        output_file: Path | None = None,
        existing_count: int = 0,
        total_count: int | None = None,
        task_completed_count: int = 0,
        task_total_count: int | None = None,
    ) -> list[EpisodeRecord]:
        try:
            from joblib import Parallel, delayed  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "joblib is required for parallel execution. "
                "Install it with: pip install joblib"
            ) from exc

        results = Parallel(n_jobs=self.n_workers, verbose=5 if self.verbose else 0)(
            delayed(self._run_one)(task, idx) for idx, task in tasks
        )
        records = list(results)
        for record, (_idx, task) in zip(records, tasks):
            record.metadata.update(self._build_episodic_metadata(task, record.steps))
        if output_file is not None:
            # Parallel workers cannot safely append to one JSONL file, so we
            # flush completed episodes from the parent process after collection.
            for progress_idx, record in enumerate(records):
                self._append_record(output_file, record)
                if self.verbose:
                    task_current = task_completed_count + progress_idx + 1
                    overall_current = existing_count + progress_idx + 1
                    logger.info(
                        "[task %d/%d | output %d/%d] task_id=%s reward=%.3f steps=%d",
                        task_current,
                        task_total_count if task_total_count is not None else (task_completed_count + len(tasks)),
                        overall_current,
                        total_count if total_count is not None else (existing_count + len(tasks)),
                        record.task_id,
                        record.total_reward,
                        record.n_steps,
                    )
        return records

    def _episode_cost_for_agent(self) -> dict[str, float]:
        config = getattr(self.agent, "config", {})
        provider = str(config.get("provider", "")).lower() if isinstance(config, dict) else ""
        if provider not in {"openai", "claude"}:
            return {}
        return dict(getattr(self.agent, "total_cost", {}) or {})

    def _run_one(self, task: Any, idx: int) -> EpisodeRecord:
        """Run a single episode and return a typed :class:`EpisodeRecord`."""
        self.agent.reset()
        obs, info = self.env.reset(options={"task": task})

        step_records: list[StepRecord] = []
        total_reward = 0.0
        terminated = False
        truncated = False
        start = time.time()
        # Snapshot of the final env.step info, used below to pull
        # termination_task into episode metadata. Remains {} if the episode
        # exits before any env.step call (e.g. agent parse error on step 0).
        _last_info: dict[str, Any] = {}

        max_steps = self.max_steps if self.max_steps is not None else self.env.max_steps

        for step_idx in range(max_steps):
            step_start = time.time()
            response = self.agent.act(obs)

            if response.is_error:
                # Never leave a half-open episode on parser failure. Submit an
                # empty fallback answer so downstream eval sees a complete
                # failed sample with prediction="" and termination_task=parse_error.
                available_tools = {
                    str(t.get("name"))
                    for t in (obs.get("available_tools", []) if isinstance(obs, dict) else [])
                    if isinstance(t, dict) and t.get("name")
                }
                if "submit" in available_tools:
                    fallback_action = "submit"
                    fallback_params = {"answer": ""}
                    obs, reward, terminated, truncated, info = self.env.step(
                        fallback_action,
                        **fallback_params,
                    )
                    recorded_action = ActionCall(
                        action=fallback_action,
                        params=fallback_params,
                        raw=response.raw,
                    )
                    recorded_direct_answer = None
                else:
                    fallback_action = ""
                    fallback_params = {}
                    obs, reward, terminated, truncated, info = self.env.step("")
                    recorded_action = None
                    recorded_direct_answer = ""
                total_reward += reward
                _last_info = dict(info)
                _last_info["termination_task"] = "parse_error"

                tool_metadata = dict(info.get("tool_metadata") or {})
                tool_metadata["parse_error"] = response.error
                tool_metadata["fallback_action"] = fallback_action or "direct_answer"
                if fallback_params:
                    tool_metadata["fallback_params"] = fallback_params

                step_records.append(StepRecord(
                    step=step_idx,
                    action=recorded_action,
                    reasoning=response.reasoning,
                    observation=obs,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    direct_answer=recorded_direct_answer,
                    tool_success=False,
                    elapsed=time.time() - start,
                    raw_request=response.raw_request,
                    raw_response=response.raw,
                    error=response.error,
                    tool_metadata=self._json_safe(tool_metadata),
                    finish_reason=response.finish_reason,
                ))
                break

            obs, reward, terminated, truncated, info = self.env.step(
                response.env_action, **response.params
            )
            total_reward += reward
            _last_info = info

            recorded_action = response.action_call
            recorded_direct_answer = response.parsed_text if response.is_text_response else None
            tool_error = ""
            tool_result = info.get("tool_result")
            if isinstance(tool_result, dict):
                tool_error = str(tool_result.get("error") or "")
            if not tool_error and isinstance(obs, dict):
                tool_error = str(obs.get("error") or "")

            step_records.append(StepRecord(
                step=step_idx,
                action=recorded_action,
                reasoning=response.reasoning,
                # Store the normalized decision view (reasoning + action) while
                # also preserving the exact backend request/response alongside it.
                direct_answer=recorded_direct_answer,
                observation=obs,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                tool_success=info.get("tool_success", True),
                validation=info.get("validation", ValidationResult()),
                elapsed=time.time() - start,
                raw_request=response.raw_request,
                raw_response=response.raw,
                tool_error=tool_error,
                tool_metadata=self._json_safe(dict(info.get("tool_metadata") or {})),
                logprobs=response.logprobs,
                finish_reason=response.finish_reason,
            ))

            if terminated or truncated:
                break

        task_id = self._task_id_for(task, idx)

        metadata: dict[str, Any] = {
            "agent_config": self._snapshot_agent_config(),
            "env_config": self._snapshot_env_config(),
        }
        # Snapshot env-side artifact registry if present. ``getattr`` keeps
        # this compatible with envs that don't produce artifacts (e.g. the
        # no-tool baseline).
        artifact_registry = getattr(self.env, "_artifact_registry", None)
        if artifact_registry:
            metadata["artifact_registry"] = self._json_safe(dict(artifact_registry))
        # Termination code (issue #99 / #100 follow-up). Captures whether
        # the submit was voluntary ("success"), issued while the
        # force-submit window had narrowed tools ("forced_submit"), or the
        # episode truncated without a submit ("max_steps_exceeded"). Falls
        # back to "max_steps_exceeded" if the env didn't emit a code and the
        # loop exited without either flag — e.g. an agent parse error.
        termination_task = _last_info.get("termination_task")
        if termination_task is None:
            if terminated:
                termination_task = "success"
            elif truncated:
                termination_task = "max_steps_exceeded"
        if termination_task is not None:
            metadata["termination_task"] = termination_task

        return EpisodeRecord(
            task_id=task_id,
            idx=idx,
            steps=step_records,
            total_reward=total_reward,
            terminated=terminated,
            truncated=truncated,
            chat=self.env.chat.full_messages,
            usage=self.agent.total_usage,
            cost=self._episode_cost_for_agent(),
            elapsed=time.time() - start,
            metadata=metadata,
        )

    @staticmethod
    def _save(results: list[EpisodeRecord], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r.to_dict(), default=str) + "\n")
        logger.info("Results saved to %s", path)

    @staticmethod
    def _task_id_for(task: Any, idx: int) -> str | int:
        if hasattr(task, "id"):
            task_id = getattr(task, "id")
            if task_id is not None:
                return task_id
        if isinstance(task, dict) and "id" in task:
            return task["id"]
        return idx

    def snapshot_run_configs(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return ``(agent_config, env_config)`` snapshots for experiment-level result files."""
        return self._snapshot_agent_config(), self._snapshot_env_config()

    def _snapshot_agent_config(self) -> dict[str, Any]:
        # Preserve the backend-ready config exactly as the agent received it so
        # downstream analysis can reproduce the run without guessing defaults.
        return self._json_safe(getattr(self.agent, "config", {}))

    def _snapshot_env_config(self) -> dict[str, Any]:
        env_config = getattr(self.env, "env_config", None)
        if env_config is None:
            return {}
        if is_dataclass(env_config):
            return self._json_safe(asdict(env_config))
        return self._json_safe(env_config)

    @classmethod
    def _json_safe(cls, value: Any) -> Any:
        if is_dataclass(value):
            value = asdict(value)
        if isinstance(value, dict):
            return {str(k): cls._json_safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._json_safe(v) for v in value]
        if isinstance(value, tuple):
            return [cls._json_safe(v) for v in value]
        if isinstance(value, Path):
            return str(value)
        return value

    @classmethod
    def _append_record(cls, path: Path, record: EpisodeRecord) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), default=str) + "\n")

    @classmethod
    def _load_existing(cls, path: Path) -> list[EpisodeRecord]:
        if not path.exists():
            return []

        records: list[EpisodeRecord] = []
        valid_lines: list[str] = []
        invalid_line_number: int | None = None

        with path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    invalid_line_number = line_number
                    break
                valid_lines.append(json.dumps(payload, default=str) + "\n")
                records.append(cls._record_from_dict(payload))

        if invalid_line_number is not None:
            # Resume from the last valid record when the JSONL tail contains a
            # partially written line from an interrupted previous run.
            backup_path = path.with_suffix(path.suffix + f".invalid_line_{invalid_line_number}.bak")
            path.replace(backup_path)
            with path.open("w", encoding="utf-8") as f:
                f.writelines(valid_lines)
            logger.warning(
                "Recovered corrupted JSONL output at %s by truncating invalid line %s. Backup saved to %s.",
                path,
                invalid_line_number,
                backup_path,
            )

        return records

    @staticmethod
    def _record_from_dict(payload: dict[str, Any]) -> EpisodeRecord:
        trajectory = payload.get("trajectory", [])
        step_records = [
            StepRecord(
                step=int(step.get("step", idx)),
                action=(
                    ActionCall(
                        action=str(step["action"].get("action", "")),
                        params=dict(step["action"].get("params", {}) or {}),
                    )
                    if isinstance(step.get("action"), dict)
                    else None
                ),
                observation={},
                reward=float(step.get("reward", 0.0)),
                terminated=bool(step.get("terminated", False)),
                truncated=bool(step.get("truncated", False)),
                reasoning=step.get("reasoning"),
                direct_answer=step.get("direct_answer"),
                tool_success=bool(step.get("tool_success", True)),
                elapsed=float(step.get("elapsed", 0.0)),
                raw_response=str(step.get("raw_response", "")),
                raw_request=list(step.get("raw_request", [])),
                error=str(step.get("error", "")),
                tool_error=str(step.get("tool_error", "")),
                tool_metadata=dict(step.get("tool_metadata", {}) or {}),
                logprobs=step.get("token_logprobs"),
                finish_reason=step.get("finish_reason"),
                validation=ValidationResult(
                    errors=list(step.get("validation_errors", [])),
                    warnings=list(step.get("validation_warnings", [])),
                ),
            )
            for idx, step in enumerate(trajectory)
            if isinstance(step, dict)
        ]

        return EpisodeRecord(
            task_id=payload.get("task_id", payload.get("idx", 0)),
            idx=int(payload.get("idx", 0)),
            steps=step_records,
            total_reward=float(payload.get("reward", 0.0)),
            terminated=bool(payload.get("terminated", False)),
            truncated=bool(payload.get("truncated", False)),
            chat=list(payload.get("chat", [])),
            usage=dict(payload.get("usage", {})),
            cost=dict(payload.get("cost", {})),
            elapsed=float(payload.get("elapsed", 0.0)),
            metadata=dict(payload.get("metadata", {})),
        )

    def _build_episodic_metadata(
        self,
        task: Any,
        step_records: list[StepRecord],
    ) -> dict[str, Any]:
        """Merge task provenance, ground truth, final prediction, and model id for evaluation.

        Applied in :meth:`_run_sequential` / :meth:`_run_parallel` after :meth:`_run_one`
        (so :meth:`_run_one` still matches upstream shape) and before JSONL append, so
        checkpoint files and :meth:`evaluate` both see the same metadata.

        Returns a plain Python ``dict`` (JSON-serializable values) merged into
        :attr:`~surgagent.core.schema.EpisodeRecord.metadata` alongside
        ``agent_config`` / ``env_config`` from :meth:`_run_one`.

        Callers and :mod:`benchmarks.metrics` normalize ``ground_truth`` /
        ``prediction`` via ``parse_*`` as needed.
        """
        episode_metadata: dict[str, Any] = {}
        gt_raw: Any = None
        if hasattr(task, "metadata") and isinstance(getattr(task, "metadata", None), dict):
            episode_metadata.update(dict(task.metadata))
        task_data = getattr(task, "data", None)
        if task_data is None and isinstance(task, dict):
            nested_data = task.get("data")
            task_data = nested_data if isinstance(nested_data, dict) else task
        if isinstance(task, dict) and isinstance(task.get("metadata"), dict):
            episode_metadata.update(dict(task["metadata"]))
        if isinstance(task_data, dict) and isinstance(task_data.get("metadata"), dict):
            episode_metadata.update(dict(task_data["metadata"]))
        if isinstance(task_data, dict):
            gt_raw = task_data.get("answer", task_data.get("ground_truth"))
            ctx = task_data.get("context")
            if isinstance(ctx, dict):
                st = ctx.get("surgery_type")
                if isinstance(st, str) and st.strip():
                    episode_metadata.setdefault("surgery_type", st.strip())

        prediction: str | None = None
        for s in reversed(step_records):
            # Include empty string: no-tool JSON ``{"answer": ""}`` is a valid prediction.
            if s.direct_answer is not None:
                prediction = str(s.direct_answer).strip()
                break
            ac = s.action
            if ac is not None and getattr(ac, "action", "") == "submit":
                params = getattr(ac, "params", None) or {}
                ans = params.get("answer")
                # ``answer`` shape is task-aware (str for phase, list for
                # tool/triplet/action, dict for cvs/skill rubric). Normalise
                # to a JSON string for downstream evaluator consumption —
                # evaluator's ``parse_label_set`` / ``normalize_triplet_answer``
                # / ``parse_dict`` already handle each canonical form.
                if ans is None:
                    continue
                if isinstance(ans, str):
                    prediction = ans.strip()
                else:
                    import json as _json  # noqa: PLC0415
                    prediction = _json.dumps(ans, ensure_ascii=True)
                break

        if gt_raw is not None:
            episode_metadata["ground_truth"] = gt_raw
        if prediction is not None:
            episode_metadata["prediction"] = prediction

        agent_cfg = getattr(self.agent, "config", None)
        if isinstance(agent_cfg, dict):
            episode_metadata.setdefault("model", str(agent_cfg.get("model", "unknown")))

        return episode_metadata
