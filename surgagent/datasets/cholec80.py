"""Lightweight Cholec80 dataset loading utilities."""

from __future__ import annotations

import csv
from pathlib import Path

from surgagent.benchmark.base import TaskInstance

# Split refs:
# - Official Cholec80 split: train 1-40, val 41-48, test 49-80.
# - CAMMA overlap recommendations (adjusted) for multi-dataset training:
#   https://github.com/CAMMA-public/camma_dataset_overlaps
_SPLIT_VIDEO_IDS = {
    # Official Cholec80 partition.
    "train": tuple(range(1, 41)),
    "val": tuple(range(41, 49)),
    "test": tuple(range(49, 81)),
    # CAMMA-adjusted partition for overlap-aware composition with CholecT50/Endoscapes.
    "train_adjusted": (
        1, 2, 3, 4, 5, 7, 8, 9, 11, 12,
        13, 15, 16, 17, 18, 19, 20, 21, 22, 23,
        24, 25, 26, 27, 28, 29, 30, 31, 33, 34,
        35, 36, 37, 38, 39, 40,
    ),
    "val_adjusted": (41, 43, 44, 45, 46, 47, 48),
    "test_adjusted": (51, 53, 54, 55, 58, 59, 61, 63, 64, 69, 73, 74, 76, 77, 80),
}

VIDEO_FPS = 25.0
SURGERY_TYPE = "laparoscopic cholecystectomy"
TOOL_LABELS = (
    "Grasper",
    "Bipolar",
    "Hook",
    "Scissors",
    "Clipper",
    "Irrigator",
    "SpecimenBag",
)

TASK_ALIASES = {
    "tool": "tool_detection",
    "tool_detection": "tool_detection",
    "phase": "phase_recognition",
    "phase_recognition": "phase_recognition",
}

MEDIA_MODES = {"auto", "image", "video", "both"}


def load_cholec80_tasks(
    data_root: str | Path,
    split: str = "test",
    task: str = "tool_detection",
    max_tasks: int | None = None,
    media_mode: str = "auto",
) -> list[TaskInstance]:
    """Load Cholec80 tasks as normalised :class:`TaskInstance` objects."""
    root = _resolve_data_root(data_root)
    task_name = _canonical_task_name(task)
    resolved_media_mode = _canonical_media_mode(media_mode)
    video_ids = _video_ids_for_split(split)

    if task_name == "tool_detection":
        tasks = _load_tool_detection_tasks(root, split, video_ids, resolved_media_mode)
    elif task_name == "phase_recognition":
        tasks = _load_phase_recognition_tasks(root, split, video_ids, resolved_media_mode)
    else:
        raise ValueError(f"Unsupported Cholec80 task '{task}'.")

    if max_tasks is not None:
        return tasks[:max_tasks]
    return tasks


def _resolve_data_root(data_root: str | Path) -> Path:
    root = Path(data_root)
    if root.name == "cholec80":
        return root
    candidate = root / "cholec80"
    if candidate.exists():
        return candidate
    return root


def _canonical_task_name(task: str) -> str:
    try:
        return TASK_ALIASES[task.lower()]
    except KeyError as exc:
        supported = ", ".join(sorted(TASK_ALIASES))
        raise ValueError(
            f"Unsupported Cholec80 task '{task}'. Supported values: {supported}"
        ) from exc


def _canonical_media_mode(media_mode: str) -> str:
    resolved = media_mode.lower()
    if resolved in MEDIA_MODES:
        return resolved
    supported = ", ".join(sorted(MEDIA_MODES))
    raise ValueError(
        f"Unsupported Cholec80 media_mode '{media_mode}'. Supported values: {supported}"
    )


def _video_ids_for_split(split: str) -> list[int]:
    if split in _SPLIT_VIDEO_IDS:
        return list(_SPLIT_VIDEO_IDS[split])
    if split == "all":
        video_ids: set[int] = set()
        for key in ("train", "val", "test"):
            split_video_ids = _SPLIT_VIDEO_IDS[key]
            video_ids.update(split_video_ids)
        return sorted(video_ids)
    if split == "all_adjusted":
        video_ids: set[int] = set()
        for key in ("train_adjusted", "val_adjusted", "test_adjusted"):
            split_video_ids = _SPLIT_VIDEO_IDS[key]
            video_ids.update(split_video_ids)
        return sorted(video_ids)
    raise ValueError(
        "Unsupported Cholec80 split "
        f"'{split}'. Supported values: "
        "train, val, test, all, train_adjusted, val_adjusted, test_adjusted, all_adjusted."
    )


def _phase_labels(root: Path) -> list[str]:
    label_path = root / "phase_class.txt"
    if not label_path.exists():
        return [
            "Preparation",
            "Calot Triangle Dissection",
            "Clipping and Cutting",
            "Gallbladder Dissection",
            "Gallbladder Packaging",
            "Cleaning and Coagulation",
            "Gallbladder Retraction",
        ]
    with label_path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def _load_tool_detection_tasks(
    root: Path,
    split: str,
    video_ids: list[int],
    media_mode: str,
) -> list[TaskInstance]:
    tasks: list[TaskInstance] = []
    goal = (
        f"This frame was captured during {SURGERY_TYPE}. "
        "Identify which surgical tools are present in this frame. "
        "Choose labels only from this list:\n"
        + "\n".join(TOOL_LABELS)
        + "\nUse the label text exactly as written. "
        "If no tool is visible, the answer should contain no labels."
    )

    for video_id in video_ids:
        video_name = f"video{video_id:02d}"
        annotation_path = root / "tool_annotations" / f"{video_name}-tool.txt"
        video_path = root / "videos" / f"{video_name}.mp4"

        with annotation_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                frame_index = int(row["Frame"])
                present_tools = [
                    label for label in TOOL_LABELS
                    if row.get(label, "0").strip() == "1"
                ]
                # Keep fallback Cholec80 answers aligned with label-list evaluation
                # and the no-tool direct-answer contract: no tools -> empty list.
                answer = present_tools
                frame_path = root / "frames" / video_name / f"frame_{frame_index:06d}.jpg"

                tasks.append(TaskInstance(
                    id=f"cholec80-tool-{video_name}-{frame_index:06d}",
                    data={
                        "goal": goal,
                        "answer": answer,
                        "frame_rate": 1.0,
                        "media": _build_media_items(
                            video_path=video_path,
                            frame_path=frame_path,
                            frame_index=frame_index,
                            media_mode=media_mode,
                        ),
                    },
                    metadata={
                        "dataset": "cholec80",
                        "task": "tool_detection",
                        "split": split,
                        "video_id": video_id,
                        "surgery_type": SURGERY_TYPE,
                    },
                ))

    return tasks


def _load_phase_recognition_tasks(
    root: Path,
    split: str,
    video_ids: list[int],
    media_mode: str,
) -> list[TaskInstance]:
    tasks: list[TaskInstance] = []
    phase_labels = _phase_labels(root)
    goal = (
        f"This frame was captured during {SURGERY_TYPE}. "
        "What is the current surgical phase shown in this frame? "
        "Return exactly one label from:\n"
        + "\n".join(phase_labels)
        + "\nUse the label text exactly as written."
    )

    for video_id in video_ids:
        video_name = f"video{video_id:02d}"
        annotation_path = root / "phase_annotations" / f"{video_name}-phase.txt"
        video_path = root / "videos" / f"{video_name}.mp4"

        with annotation_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                frame_index = int(row["Frame"])
                if frame_index % int(VIDEO_FPS) != 0:
                    continue

                frame_path = root / "frames" / video_name / f"frame_{frame_index:06d}.jpg"
                phase_label = row["Phase"].strip()
                tasks.append(TaskInstance(
                    id=f"cholec80-phase-{video_name}-{frame_index:06d}",
                    data={
                        "goal": goal,
                        "answer": phase_label,
                        "frame_rate": 1.0,
                        "media": _build_media_items(
                            video_path=video_path,
                            frame_path=frame_path,
                            frame_index=frame_index,
                            media_mode=media_mode,
                        ),
                    },
                    metadata={
                        "dataset": "cholec80",
                        "task": "phase_recognition",
                        "task_level": "L2",
                        "split": split,
                        "video_id": video_id,
                        "frame_id": frame_index,
                        "surgery_type": SURGERY_TYPE,
                    },
                ))

    return tasks


def _build_media_items(
    video_path: Path,
    frame_path: Path,
    frame_index: int,
    media_mode: str,
) -> list[dict[str, str | int | float]]:
    if media_mode == "auto":
        media_mode = "image"

    media: list[dict[str, str | int | float]] = []
    timestamp_sec = frame_index / VIDEO_FPS

    if media_mode in {"video", "both"}:
        media.append({
            "kind": "video",
            "role": "primary" if media_mode == "video" else "source",
            "path": str(video_path),
            "mime_type": "video/mp4",
        })

    if media_mode in {"image", "both"}:
        media.append({
            "kind": "image",
            "role": "primary",
            "path": str(frame_path),
            "mime_type": "image/jpeg",
            "frame_index": frame_index,
            "timestamp_sec": timestamp_sec,
        })

    return media
