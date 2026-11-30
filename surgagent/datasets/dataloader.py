"""Unified DataLoader: load preprocessed data by dataset, task, and split.

Directory structure: {data_root}/{dataset}/{split}/{task}.jsonl
See docs/data_format.md for details.
"""

import json
from pathlib import Path
from typing import Any

from surgagent.benchmark.base import TaskInstance

# Context flag: any dataset/task can opt in by setting ``expand_interval_media`` (see below).
EXPAND_INTERVAL_MEDIA_KEY = "expand_interval_media"


def load_goal_template(
    data_root: str | Path,
    dataset: str,
    task: str,
) -> str:
    """Load goal template from txt. Path: {data_root}/{dataset}/templates/{task}.txt"""
    root = Path(data_root).resolve()
    path = root / dataset / "templates" / f"{task}.txt"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def load_tasks_from_jsonl(
    data_root: str | Path,
    dataset: str,
    task: str,
    split: str,
    max_tasks: int | None = None,
    resolve_paths: bool = True,
    media_base: str | Path | None = None,
    jsonl_path: str | Path | None = None,
) -> list[TaskInstance]:
    """Load TaskInstance list from unified JSONL format.

    - goal is loaded from {data_root}/{dataset}/templates/{task}.txt, {labels} filled from labels/{task}.txt
      using newline-separated rendering for prompt readability
    - frame_rate defaults to 1 when missing
    - If ``metadata["expand_interval_media"]`` (or ``context["expand_interval_media"]`` for
      backwards compatibility) is true (or ``"1hz"`` / ``"second_grid"``), and ``media`` has
      1–2 items with ``interval_start_sec`` / ``interval_end_sec`` (and optional ``video_fps``),
      ``media`` is expanded to every integer second in that interval before path resolution.
      ``metadata`` takes precedence over ``context`` for all interval fields.
      See :func:`_expand_interval_media_if_needed`.
    - media path is resolved relative to media_base (default data_root) when relative

    Parameters
    ----------
    data_root:
        Data root directory containing {dataset}/{split}/{task}.jsonl
    dataset:
        Dataset name, e.g. cholect50, cholec80, cholec80-CVS
    task:
        Task name, e.g. tool_detection, phase_recognition, cvs_assessment
    split:
        Split name, e.g. train, val, test
    max_tasks:
        Maximum number of tasks to load
    resolve_paths:
        If True, resolve relative media paths to absolute
    media_base:
        Base for resolving relative paths, default data_root. Use data_root.parent
        when paths in JSONL are relative to project root (e.g. cholect50-challenge-val/videos/...).
    jsonl_path:
        Optional explicit JSONL path. Defaults to ``{data_root}/{dataset}/{split}/{task}.jsonl``.
    Returns
    -------
    list[TaskInstance]
    """
    root = Path(data_root).resolve()
    path = Path(jsonl_path).resolve() if jsonl_path is not None else root / dataset / split / f"{task}.jsonl"

    if not path.exists():
        return []

    dataset_root = (root / dataset).resolve()
    if media_base:
        base_for_paths = Path(media_base).resolve()
    else:
        # Benchmark JSONLs commonly store media relative to the dataset root
        # (for example ``cholect50-challenge-val/...`` under ``data/cholect50``).
        base_for_paths = dataset_root if dataset_root.exists() else root
    goal_template = load_goal_template(root, dataset, task)
    labels = load_label_space(root, dataset, task) if "{labels}" in goal_template else []
    labels_str = "\n".join(labels) if labels else ""
    triplet_spaces = _load_triplet_label_spaces(root, dataset) if "{instruments}" in goal_template else {}

    tasks: list[TaskInstance] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            task_id = record.pop("id", None) or record.get("id")
            metadata = record.pop("metadata", {})
            if task_id is None:
                task_id = str(len(tasks))

            # Build goal from template
            if goal_template:
                ctx = record.get("context") or {}
                meta_sub = metadata or {}
                surgery_type = ctx.get("surgery_type") or meta_sub.get("surgery_type", "")
                goal = goal_template.replace("{labels}", labels_str)
                goal = goal.replace("{instrument}", str(ctx.get("instrument") or meta_sub.get("instrument", "")))
                goal = goal.replace("{surgery_type}", str(surgery_type))
                for k, v in triplet_spaces.items():
                    goal = goal.replace(f"{{{k}}}", v)
                record["goal"] = goal

            if record.get("frame_rate") is None:
                record["frame_rate"] = 1.0

            _expand_interval_media_if_needed(record, metadata)

            if resolve_paths and base_for_paths is not None:
                _resolve_media_paths(
                    record.get("media", []),
                    base_for_paths,
                    root,
                    dataset_root=dataset_root,
                )

            data = {k: v for k, v in record.items() if k != "metadata"}
            tasks.append(TaskInstance(id=task_id, data=data, metadata=metadata))
            if max_tasks is not None and len(tasks) >= max_tasks:
                break

    return tasks


def _wants_interval_media_expansion(source: dict[str, Any]) -> bool:
    """Whether a dict opts in to expanding endpoint-only ``media`` to all 1 Hz frames."""
    v = source.get(EXPAND_INTERVAL_MEDIA_KEY)
    if v is True:
        return True
    if isinstance(v, str) and v.lower() in ("1hz", "second_grid", "seconds", "true", "yes", "1"):
        return True
    return False


def _expand_interval_media_if_needed(record: dict[str, Any], metadata: dict[str, Any] | None = None) -> None:
    """Expand compact ``media`` (1–2 endpoints) to every second in the annotated interval.

    **Opt-in:** set ``expand_interval_media`` to ``True`` or ``"1hz"`` in either
    ``metadata`` or ``context`` (metadata takes precedence).

    **Required fields:** ``interval_start_sec``, ``interval_end_sec``. Optional:
    ``video_fps`` (default 25), ``interval_media_basename`` (default ``frame_{stem:06d}.jpg``
    as a `.format` template with integer ``stem`` = ``second_index * video_fps``).
    These fields are read from ``metadata`` first, falling back to ``context``.

    **Convention:** ``media`` must have 1 or 2 items (endpoints). Paths for intermediate
    seconds are built from the **parent directory** of the first media path plus the
    basename template. Rows with 3+ media entries are left unchanged (explicit list).

    Operates in-place on ``record``.
    """
    meta = metadata or record.get("metadata") or {}
    ctx = record.get("context") or {}
    # metadata takes precedence; fall back to context for backwards compatibility
    src = meta if _wants_interval_media_expansion(meta) else ctx if _wants_interval_media_expansion(ctx) else None
    if src is None:
        return
    media = record.get("media")
    if not isinstance(media, list) or len(media) not in (1, 2):
        return
    if "interval_start_sec" not in src or "interval_end_sec" not in src:
        return
    first = media[0]
    if not isinstance(first, dict) or not first.get("path"):
        return

    t0 = int(src["interval_start_sec"])
    t1 = int(src["interval_end_sec"])
    if t1 < t0:
        t0, t1 = t1, t0
    fps = int(src.get("video_fps") or 25)
    fps = max(1, fps)
    mid = (t0 + t1) // 2

    parent = Path(str(first["path"]).replace("\\", "/")).parent.as_posix()
    mime = str(first.get("mime_type") or "image/jpeg")
    kind = str(first.get("kind") or "image")
    basename_tpl = str(src.get("interval_media_basename") or "frame_{stem:06d}.jpg")

    out: list[dict[str, Any]] = []
    for idx, s in enumerate(range(t0, t1 + 1)):
        stem = s * fps
        try:
            filename = basename_tpl.format(stem=stem)
        except (KeyError, ValueError):
            filename = f"frame_{stem:06d}.jpg"
        rel_path = f"{parent}/{filename}"
        if idx == 0:
            role = "primary"
        elif s == t1 and t1 != t0:
            role = "interval_end"
        elif s == t0:
            role = "interval_start"
        elif s == mid:
            role = "interval_mid"
        else:
            role = "interval_support"
        out.append(
            {
                "kind": kind,
                "role": role,
                "path": rel_path,
                "mime_type": mime,
                "frame_index": stem,
                "second_index": s,
                "timestamp_sec": float(s),
            }
        )
    record["media"] = out


def _resolve_media_paths(
    media: list[dict[str, Any]],
    base: Path,
    root: Path,
    dataset_root: Path | None = None,
) -> None:
    """Resolve relative media paths to absolute (in-place).

    Tries candidate bases in order: base, dataset_root, root (data_root),
    root.parent.
    Uses the first path that exists; otherwise uses base.
    """
    candidate_bases = [base]
    if dataset_root is not None:
        candidate_bases.append(dataset_root)
    candidate_bases.extend([root, root.parent])
    for item in media:
        if not isinstance(item, dict):
            continue
        path_val = item.get("path")
        if isinstance(path_val, str) and path_val and not Path(path_val).is_absolute():
            rel_path = Path(path_val)
            relative_candidates = [rel_path]
            # Some packaged JSONLs keep a stale top-level directory like
            # ``cholect50-challenge-val/videos/...`` while the extracted assets
            # actually live under ``videos/...`` inside the dataset root.
            if len(rel_path.parts) > 1:
                relative_candidates.append(Path(*rel_path.parts[1:]))

            resolved = base / rel_path
            for cand in candidate_bases:
                for rel in relative_candidates:
                    trial = cand / rel
                    if trial.exists():
                        resolved = trial
                        break
                if resolved.exists():
                    break
            item["path"] = str(resolved.resolve())


def load_label_space(
    data_root: str | Path,
    dataset: str,
    task: str,
    suffix: str | None = None,
) -> list[str]:
    """Load task label space from txt file.

    Path: {data_root}/{dataset}/labels/{task}.txt (or {task}_{suffix}.txt if suffix given).

    Parameters
    ----------
    data_root:
        Data root directory
    dataset:
        Dataset name, e.g. cholect50
    task:
        Task name, e.g. tool_detection, phase_recognition, triplet_detection
    suffix:
        Optional suffix for label file, e.g. "instruments" -> triplet_detection_instruments.txt

    Returns
    -------
    list[str]
        List of labels, empty if file does not exist
    """
    root = Path(data_root).resolve()
    fname = f"{task}_{suffix}.txt" if suffix else f"{task}.txt"
    path = root / dataset / "labels" / fname
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_triplet_label_spaces(root: Path, dataset: str) -> dict[str, str]:
    """Load instruments, verbs, targets from triplet_detection_label_space.txt."""
    path = root / dataset / "labels" / "triplet_detection_label_space.txt"
    out: dict[str, str] = {"instruments": "", "verbs": "", "targets": ""}
    if not path.exists():
        return out
    current: list[str] = []
    section: str | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            if section:
                out[section] = "\n".join(current)
            section = line[1:-1].lower()
            current = []
        elif section and line:
            current.append(line)
    if section:
        out[section] = "\n".join(current)
    return out
