"""CholecT50 dataset loading: raw annotations → TaskInstance.

Used by scripts/preprocess/cholect50_to_jsonl.py (which adds export, triplet
aggregation, path prefix). Supports four tasks:
- tool_detection     : L1 — which instruments are present in this frame
- tool_localization  : L1 — where is the instrument (bounding box)
- triplet_detection  : L2 — what action is being performed (instrument, verb, target)
- phase_recognition  : L2 — what surgical phase is this frame in

Reference:
    Nwoye et al. Rendezvous: Attention Mechanisms for the Recognition of
    Surgical Action Triplets in Endoscopic Videos.
    Medical Image Analysis, 78, 2022.
"""

from __future__ import annotations

import json
from pathlib import Path

from surgagent.benchmark.base import TaskInstance

SURGERY_TYPE = "laparoscopic cholecystectomy"

# CholecT50 challenge fixed split (CAMMA official challenge variant).
_SPLIT_VIDEO_IDS = {
    "train": [
        1, 15, 26, 40, 52, 79, 2, 27, 43, 56, 66, 4, 22, 31, 47, 57, 68, 23, 35, 48,
        60, 70, 13, 25, 49, 62, 75, 8, 12, 29, 50, 78, 6, 51, 10, 73, 14, 32, 80, 42,
    ],
    "val": [5, 18, 36, 65, 74],
    "test": [92, 96, 103, 110, 111],
}

VIDEO_FPS = 1.0  # CholecT50 challenge uses 1 fps
MEDIA_MODES = {"auto", "image", "video", "both"}

TASK_ALIASES = {
    "tool":              "tool_detection",
    "tool_detection":    "tool_detection",
    "phase":             "phase_recognition",
    "phase_recognition": "phase_recognition",
    "triplet":           "triplet_detection",
    "triplet_detection": "triplet_detection",
    "bbox":              "tool_localization",
    "localization":      "tool_localization",
    "tool_localization": "tool_localization",
}


# ── entry point ───────────────────────────────────────────────────────────────

def load_cholect50_tasks(
    data_root: str | Path,
    split: str = "test",
    task: str = "tool_detection",
    max_tasks: int | None = None,
    media_mode: str = "auto",
) -> list[TaskInstance]:
    """Load CholecT50 tasks as normalised TaskInstance objects.

    Parameters
    ----------
    data_root:
        Root directory of the CholecT50 dataset (e.g. cholect50-challenge-val).
    split:
        Dataset split: "train", "val", "test", or "all".
    task:
        One of: tool_detection, phase_recognition, triplet_detection, tool_localization.
    max_tasks:
        Optional cap on the number of tasks returned.
    media_mode:
        "auto" (default, image only), "image", "video", or "both".
    """
    root = _resolve_data_root(data_root)
    task_name = _canonical_task_name(task)
    resolved_media_mode = _canonical_media_mode(media_mode)
    video_ids = _video_ids_for_split(root, split)

    tasks: list[TaskInstance] = []

    for video_id in video_ids:
        video_name = f"VID{video_id:02d}"
        json_path = _find_annotation_file(root, video_name)

        if json_path is None:
            continue

        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        categories = data["categories"]
        # Normalize phase names: raw annotations use hyphens; use spaces for
        # consistency with other datasets (e.g. HeiChole).
        if "phase" in categories:
            categories["phase"] = {k: v.replace("-", " ") for k, v in categories["phase"].items()}
        video_path = root / "videos" / f"{video_name}.mp4"

        for frame_id_str, vectors in data["annotations"].items():
            frame_id = int(frame_id_str)
            frame_path = _resolve_frame_path(root, video_name, frame_id)
            if not frame_path.exists():
                continue
            if frame_path.stat().st_size < 10_000:  # skip black / corrupted frames
                continue

            if task_name == "tool_detection":
                task_items = _build_tool_detection(
                    video_name, frame_id, frame_path, video_path,
                    vectors, categories, split, resolved_media_mode,
                )
            elif task_name == "phase_recognition":
                task_items = _build_phase_recognition(
                    video_name, frame_id, frame_path, video_path,
                    vectors, categories, split, resolved_media_mode,
                )
            elif task_name == "triplet_detection":
                task_items = _build_triplet_detection(
                    video_name, frame_id, frame_path, video_path,
                    vectors, categories, split, resolved_media_mode,
                )
            elif task_name == "tool_localization":
                task_items = _build_tool_localization(
                    video_name, frame_id, frame_path, video_path,
                    vectors, categories, split, resolved_media_mode,
                )
            else:
                task_items = []

            tasks.extend(task_items)

    if max_tasks is not None:
        return tasks[:max_tasks]
    return tasks


# ── task builders ─────────────────────────────────────────────────────────────

def _build_tool_detection(
    video_name, frame_id, frame_path, video_path,
    vectors, categories, split, media_mode: str,
) -> list[TaskInstance]:
    """L1 — Which instruments are present in this frame?"""
    if not vectors:
        return []

    # Collect unique present instruments (skip null_verb/null_target only entries)
    instruments = sorted({
        categories["instrument"][str(vec[1])]
        for vec in vectors
        if str(vec[1]) in categories["instrument"]
    })
    answer = instruments  # list; empty list means no instrument visible
    phase_name = ""
    for vec in vectors:
        phase_id = str(vec[14])
        if phase_id in categories["phase"]:
            phase_name = categories["phase"][phase_id]
            break

    return [TaskInstance(
        id=f"cholect50-tool_detection-{split}-{video_name}-{frame_id:06d}",
        data={
            "goal": (
                f"This frame was captured during {SURGERY_TYPE}. "
                "Which distinct surgical instrument types are visible in this frame? "
                "Choose labels only from:\n"
                + "\n".join(categories["instrument"].values())
                + "\nUse the label text exactly as written. "
                "If no instrument is visible, the answer should contain no labels."
            ),
            "answer": answer,
            "frame_rate": VIDEO_FPS,
            "media": _build_media_items(
                video_path=video_path,
                frame_path=frame_path,
                frame_index=frame_id,
                media_mode=media_mode,
            ),
        },
        metadata={
            "dataset": "cholect50",
            "task": "tool_detection",
            "task_level": "L1",
            "split": split,
            "video_id": video_name,
            "frame_id": frame_id,
            "surgery_type": SURGERY_TYPE,
            "phase_hint": phase_name,
        },
    )]


def _build_phase_recognition(
    video_name, frame_id, frame_path, video_path,
    vectors, categories, split, media_mode: str,
) -> list[TaskInstance]:
    """L2 — What is the current surgical phase?"""
    if not vectors:
        return []

    phase_name = ""
    for vec in vectors:
        phase_id = str(vec[14])
        if phase_id in categories["phase"]:
            phase_name = categories["phase"][phase_id]
            break
    if not phase_name:
        return []

    return [TaskInstance(
        id=f"cholect50-phase_recognition-{split}-{video_name}-{frame_id:06d}",
        data={
            "goal": (
                f"This frame was captured during {SURGERY_TYPE}. "
                "What is the current surgical phase shown in this frame? "
                "Return exactly one label from:\n"
                + "\n".join(categories["phase"].values()) + "\n"
                "Use the label text exactly as written."
            ),
            "answer": phase_name,
            "frame_rate": VIDEO_FPS,
            "media": _build_media_items(
                video_path=video_path,
                frame_path=frame_path,
                frame_index=frame_id,
                media_mode=media_mode,
            ),
        },
        metadata={
            "dataset": "cholect50",
            "task": "phase_recognition",
            "task_level": "L2",
            "split": split,
            "video_id": video_name,
            "frame_id": frame_id,
            "surgery_type": SURGERY_TYPE,
        },
    )]


def _build_triplet_detection(
    video_name, frame_id, frame_path, video_path,
    vectors, categories, split, media_mode: str,
) -> list[TaskInstance]:
    """L2 — What surgical actions are being performed? (one task per triplet instance)"""
    tasks = []

    null_verb_ids = _null_label_ids(categories.get("verb", {}))
    null_target_ids = _null_label_ids(categories.get("target", {}))

    for vec_idx, vec in enumerate(vectors):
        verb_id = vec[7]
        target_id = vec[8]

        # Skip invalid/null triplets.
        if verb_id < 0 or target_id < 0:
            continue
        if str(verb_id) in null_verb_ids or str(target_id) in null_target_ids:
            continue

        triplet_str = categories["triplet"].get(str(vec[0]))  # "grasper,grasp,gallbladder"
        if not triplet_str:
            continue
        phase_name = categories["phase"].get(str(vec[14]), "")

        tasks.append(TaskInstance(
            id=f"cholect50-triplet_detection-{split}-{video_name}-{frame_id:06d}-{vec_idx}",
            data={
                "goal": (
                    f"This frame was captured during {SURGERY_TYPE}. "
                    "What surgical action is being performed in this frame? "
                    "Provide the instrument, verb, and target using the dataset label text exactly as written."
                ),
                "answer": triplet_str,
                "frame_rate": VIDEO_FPS,
                "media": _build_media_items(
                    video_path=video_path,
                    frame_path=frame_path,
                    frame_index=frame_id,
                    media_mode=media_mode,
                ),
            },
            metadata={
                "dataset": "cholect50",
                "task": "triplet_detection",
                "task_level": "L2",
                "split": split,
                "video_id": video_name,
                "frame_id": frame_id,
                "vec_idx": vec_idx,
                "surgery_type": SURGERY_TYPE,
                "phase_hint": phase_name,
            },
        ))

    return tasks


def _build_tool_localization(
    video_name, frame_id, frame_path, video_path,
    vectors, categories, split, media_mode: str,
) -> list[TaskInstance]:
    """L1 — Where is the instrument? (one task per instrument instance)"""
    tasks = []

    for vec_idx, vec in enumerate(vectors):
        instrument_name = categories["instrument"].get(str(vec[1]))
        if not instrument_name:
            continue
        bbox_x1, bbox_y1, bbox_w, bbox_h = vec[3], vec[4], vec[5], vec[6]
        # CholecT50 Release 2.0 may not include bbox labels; they appear as -1.
        if min(bbox_x1, bbox_y1, bbox_w, bbox_h) < 0:
            continue
        phase_name = categories["phase"].get(str(vec[14]), "")

        tasks.append(TaskInstance(
            id=f"cholect50-tool_localization-{split}-{video_name}-{frame_id:06d}-{vec_idx}",
            data={
                "goal": (
                    f"This frame was captured during {SURGERY_TYPE}. "
                    f"Locate the {instrument_name} in this frame. "
                    "Provide the normalized x1, y1, w, and h of its bounding box, "
                    "where x1 and y1 are the top-left corner and w and h are the box width and height. "
                    "Infer coordinates from the current image; any example numbers shown elsewhere are illustrative only and should not be copied."
                ),
                "answer": [{
                    "instrument": instrument_name,
                    "x1": bbox_x1,
                    "y1": bbox_y1,
                    "w":  bbox_w,
                    "h":  bbox_h,
                }],
                "frame_rate": VIDEO_FPS,
                "media": _build_media_items(
                    video_path=video_path,
                    frame_path=frame_path,
                    frame_index=frame_id,
                    media_mode=media_mode,
                ),
            },
            metadata={
                "dataset": "cholect50",
                "task": "tool_localization",
                "task_level": "L1",
                "split": split,
                "video_id": video_name,
                "frame_id": frame_id,
                "vec_idx": vec_idx,
                "surgery_type": SURGERY_TYPE,
                "phase_hint": phase_name,
                "instrument": instrument_name,
            },
        ))

    return tasks


# ── helpers ───────────────────────────────────────────────────────────────────

def _build_media_items(
    video_path: Path,
    frame_path: Path,
    frame_index: int,
    media_mode: str,
) -> list[dict[str, str | int | float]]:
    """Build media list for TaskInstance, matching cholec80 behaviour."""
    if media_mode == "auto":
        media_mode = "image"

    media: list[dict[str, str | int | float]] = []
    timestamp_sec = float(frame_index) / VIDEO_FPS

    if media_mode in {"video", "both"} and video_path.exists():
        media.append({
            "kind": "video",
            "role": "primary" if media_mode == "video" else "source",
            "path": str(video_path),
            "mime_type": "video/mp4",
        })

    if media_mode in {"image", "both"}:
        suffix = frame_path.suffix.lower()
        image_mime = "image/png" if suffix == ".png" else "image/jpeg"
        media.append({
            "kind": "image",
            "role": "primary",
            "path": str(frame_path),
            "mime_type": image_mime,
            "frame_index": frame_index,
            "timestamp_sec": timestamp_sec,
        })

    return media


def _resolve_frame_path(root: Path, video_name: str, frame_id: int) -> Path:
    """Resolve frame path; support both frames/VID*/frame_*.jpg and videos/VID*/*.png."""
    candidates = [
        root / "frames" / video_name / f"frame_{frame_id:06d}.jpg",
        root / "frames" / video_name / f"{frame_id:06d}.jpg",
        root / "frames" / video_name / f"{frame_id:06d}.png",
        root / "videos" / video_name / f"{frame_id:06d}.png",
        root / "videos" / video_name / f"frame_{frame_id:06d}.jpg",
        # Common layout: annotations under one folder, frames under sibling videos/.
        root.parent / "videos" / video_name / f"{frame_id:06d}.png",
        root.parent / "videos" / video_name / f"frame_{frame_id:06d}.jpg",
        # cholect50-challenge-val ships labels only; its frames are CholecT50's.
        root.parent / "cholect50" / "videos" / video_name / f"{frame_id:06d}.png",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]  # fallback to standard path for downstream logic


def _find_annotation_file(root: Path, video_name: str) -> Path | None:
    """Find annotation JSON: try labels/ then annotations/ (challenge-val vs full)."""
    for subdir in ("labels", "annotations"):
        path = root / subdir / f"{video_name}.json"
        if path.exists():
            return path
    return None


def _resolve_data_root(data_root: str | Path) -> Path:
    root = Path(data_root)
    if root.name in ("cholect50", "cholect50-challenge-val"):
        return root
    for name in ("cholect50-challenge-val", "cholect50"):
        candidate = root / name
        if candidate.exists():
            return candidate
    return root


def _canonical_media_mode(media_mode: str) -> str:
    resolved = media_mode.lower()
    if resolved in MEDIA_MODES:
        return resolved
    supported = ", ".join(sorted(MEDIA_MODES))
    raise ValueError(
        f"Unsupported CholecT50 media_mode '{media_mode}'. Supported: {supported}"
    )


def _canonical_task_name(task: str) -> str:
    try:
        return TASK_ALIASES[task.lower()]
    except KeyError as exc:
        supported = ", ".join(sorted(TASK_ALIASES))
        raise ValueError(
            f"Unsupported CholecT50 task '{task}'. Supported: {supported}"
        ) from exc


def _null_label_ids(space: dict[str, str]) -> set[str]:
    """Return IDs whose label name starts with null_ (e.g. null_verb, null_target)."""
    return {k for k, v in space.items() if isinstance(v, str) and v.startswith("null_")}


def _video_ids_for_split(root: Path, split: str) -> list[int]:
    """Get video IDs for split using official paper split, filtered by local availability when present."""
    # Special case: official challenge validation package is a standalone val set.
    # tool_localization is routed here; use last video (sorted) as test, rest as train.
    if root.name == "cholect50-challenge-val":
        discovered = sorted(_discover_video_ids(root))
        if split == "test":
            return discovered[-1:] if discovered else []
        if split == "train":
            return discovered[:-1] if discovered else []
        if split in {"val", "all"}:
            return discovered

    if split in _SPLIT_VIDEO_IDS:
        fixed_ids = list(_SPLIT_VIDEO_IDS[split])
        discovered = set(_discover_video_ids(root))
        if discovered:
            return sorted(v for v in fixed_ids if v in discovered)
        return fixed_ids
    if split == "all":
        ids: set[int] = set()
        for v in _SPLIT_VIDEO_IDS.values():
            ids.update(v)
        discovered = set(_discover_video_ids(root))
        if discovered:
            return sorted(v for v in ids if v in discovered)
        return sorted(ids)
    raise ValueError(
        f"Unsupported split '{split}'. Supported: train, val, test, all."
    )


def _discover_video_ids(root: Path) -> list[int]:
    """Discover video IDs from labels/ or annotations/ (e.g. cholect50-challenge-val)."""
    ids: list[int] = []
    for subdir in ("labels", "annotations"):
        dir_path = root / subdir
        if not dir_path.is_dir():
            continue
        for p in dir_path.glob("VID*.json"):
            try:
                vid = int(p.stem[3:])  # VID68 -> 68
                ids.append(vid)
            except ValueError:
                continue
    return sorted(set(ids))
