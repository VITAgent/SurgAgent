#!/usr/bin/env python3
"""Preprocess EndoVis HeiChole CSV annotations into unified SurgAgentGym JSONL.

Reads per-video CSV files (no header; first column = frame index for frame tasks):

  - ``Hei-CholeXX_Annotation_Action.csv``   → ``action_recognition`` (4-way multi-label)
  - ``Hei-CholeXX_Annotation_Phase.csv``    → ``phase_recognition`` (7 phases, single label)
  - ``Hei-CholeXX_Annotation_Instrument.csv`` → ``tool_detection`` (7 instrument classes + reserved cols)

Skill CSVs (one row, five comma-separated integers 1–5). JSONL rows follow **Cholec80-CVS**:
endpoint JPEGs (``interval_start`` / ``interval_end`` or ``primary`` if one second),
``interval_*_sec``, ``video_fps``, ``expand_interval_media``.

  - ``Hei-CholeXX_Skill.csv`` → ``skill_assessment``: interval **[0, last annotated second]** on the main video timeline
  - ``Hei-CholeXX_Calot_Skill.csv`` → ``calot_skill_assessment``: interval = **longest contiguous phase 1** (Calot triangle dissection) from ``_Annotation_Phase.csv``
  - ``Hei-CholeXX_Dissection_Skill.csv`` → ``dissection_skill_assessment``: interval = **longest contiguous phase 3** (gallbladder dissection)

**Sampling (1 Hz from 25 fps source):** only frames whose index satisfies
``frame_index % video_fps == 0`` are emitted (0, 25, 50, …). On-disk JPEG names use
the **source frame index** (six digits): ``frame_000000.jpg`` (second 0), ``frame_000025.jpg`` (second 1), …

**Frame tasks (phase / action / tool)** are **static** (CholecT50-style): one ``primary``
image per row, **no** ``interval_*_sec`` or ``expand_interval_media`` in ``context``.

**Where to put JPEGs** (under ``{output_root}``, e.g. ``data/``)::

  heichole/frames/Hei-Chole10/frame_000000.jpg   # source frame 0  → second 0
  heichole/frames/Hei-Chole10/frame_000025.jpg  # source frame 25 → second 1
  heichole/frames/Hei-Chole10/frame_000050.jpg  # second 2
  ...

You only need files at **multiples of 25** in the stem if you work at 1 Hz; intermediate
frames (e.g. ``frame_000001.jpg``) are **not** required unless you change ``video_fps`` /
sampling.

Output layout::

  {output_root}/heichole/{split}/{task}.jsonl
  {output_root}/heichole/labels/{task}.txt
  {output_root}/heichole/templates/{task}.txt

Extract 1 Hz JPEGs from each ``Hei-CholeXX.mp4`` first::

    python scripts/preprocess/extract_heichole_frames.py \\
        --videos-dir data/heichole/Videos/Full --output-root data

Then run once (dataset root, with ``Annotations/Action|Phase|Instrument|Skill/`` subfolders)::

    python scripts/preprocess/preprocess_heichole.py \\
        --source-dir data/heichole \\
        --output-root data \\
        --debug

The split is fixed and matches SurgKnowBench: the 24 publicly released videos
are sorted by id string and every second one (odd 0-indexed position) is held
out as test, giving 12 test / 12 train (test = Hei-Chole2, 3, 5, 7, 9, 10, 12,
14, 16, 18, 21, 23).

Legacy layout: all ``Hei-CholeXX_*.csv`` directly under ``--source-dir`` (no ``Annotations/``) still works.

Optional: ``--require-frames`` skips a frame row if that JPEG is missing. For **skill**
rows, all seconds in ``[interval_start_sec, interval_end_sec]`` must exist when set.
Optional: ``--debug`` writes ``*_debug.jsonl`` for the **test** split only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, TextIO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _keep_existing import write_unless_exists  # noqa: E402

# Task levels (HeiChole): align naming with CholecT50-style L1/L2; skill = L4.
TASK_LEVEL_TOOL = "L1"
TASK_LEVEL_PHASE_ACTION = "L2"
TASK_LEVEL_SKILL = "L4"

# ---------------------------------------------------------------------------
# Label spaces (EndoVis / HeiChole challenge, simplified CSVs)
# ---------------------------------------------------------------------------

VIDEO_FPS_DEFAULT = 25

PHASE_NAMES = [
    "preparation",
    "calot triangle dissection",
    "clipping and cutting",
    "gallbladder dissection",
    "gallbladder packaging",
    "cleaning and coagulation",
    "gallbladder retraction",
]

# We use the first 7 named instrument columns from the simplified annotation CSV as the
# benchmark tool label space. The raw simple/detailed HeiChole instrument files contain
# additional columns beyond these 7, which are not exposed in this prompt/task export.
TOOL_NAMES = [
    "grasper",
    "clipper",
    "coagulation",
    "scissors",
    "suction-irrigation",
    "specimen bag",
    "stapler",
]

# We use the 4 action labels from the simplified action CSV. The detailed action files
# contain additional columns that are not exposed in this prompt/task export.
ACTION_NAMES = ["grasp", "hold", "cut", "clip"]

SKILL_KEYS = [
    "depth_perception",
    "bimanual_dexterity",
    "efficiency",
    "tissue_handling",
    "case_difficulty",
]

FRAME_TASKS = (
    "action_recognition",
    "phase_recognition",
    "tool_detection",
)
SKILL_TASKS = (
    "skill_assessment",
    "calot_skill_assessment",
    "dissection_skill_assessment",
)

GOAL_TEMPLATES: dict[str, str] = {
    "action_recognition": (
        "This frame was captured during {surgery_type}. "
        "Identify every distinct surgical action visible in this frame. "
        "One or multiple actions may apply. "
        "Choose labels only from the following list:\n"
        "{labels}\n"
        "Use the label text exactly as written. "
        "If no action is visible, the answer should contain no labels."
    ),
    "phase_recognition": (
        "This frame was captured during {surgery_type}. "
        "What is the current surgical phase shown in this frame? "
        "Reply with exactly one label copied verbatim from the following list:\n"
        "{labels}\n"
        "Use the label text exactly as written."
    ),
    "tool_detection": (
        "This frame was captured during {surgery_type}. "
        "Identify every distinct surgical instrument type visible in this frame. "
        "Multiple visible instances may belong to the same type, but list each visible type only once. "
        "Choose labels only from the following list:\n"
        "{labels}\n"
        "Use the label text exactly as written. "
        "If no instrument is visible, the answer should contain no labels."
    ),
    "skill_assessment": (
        "This task is surgical skill assessment over the provided full-procedure temporal interval from {surgery_type}. "
        "Assess the entire interval on the following five criteria, using an integer from 1 to 5 for each:\n"
        "- depth_perception: judgment of spatial relationships and distances\n"
        "- bimanual_dexterity: coordination of both hands and instruments\n"
        "- efficiency: economy and fluency of motion and workflow\n"
        "- tissue_handling: care and appropriateness when manipulating tissue\n"
        "- case_difficulty: overall technical difficulty of the case or interval\n\n"
        "Use exactly these score keys: depth_perception, bimanual_dexterity, efficiency, tissue_handling, case_difficulty. "
        "Each value must be an integer from 1 to 5. "
        "Assign each score independently from the current interval; any example numbers shown elsewhere are illustrative only and should not be copied. "
        "Do not add a total score, explanations, markdown, or extra keys."
    ),
    "calot_skill_assessment": (
        "This task is surgical skill assessment over the provided Calot triangle dissection temporal interval from {surgery_type}. "
        "Assess the entire interval on the following five criteria, using an integer from 1 to 5 for each:\n"
        "- depth_perception: judgment of spatial relationships and distances\n"
        "- bimanual_dexterity: coordination of both hands and instruments\n"
        "- efficiency: economy and fluency of motion and workflow\n"
        "- tissue_handling: care and appropriateness when manipulating tissue\n"
        "- case_difficulty: overall technical difficulty of the case or interval\n\n"
        "Use exactly these score keys: depth_perception, bimanual_dexterity, efficiency, tissue_handling, case_difficulty. "
        "Each value must be an integer from 1 to 5. "
        "Assign each score independently from the current interval; any example numbers shown elsewhere are illustrative only and should not be copied. "
        "Do not add a total score, explanations, markdown, or extra keys."
    ),
    "dissection_skill_assessment": (
        "This task is surgical skill assessment over the provided gallbladder dissection temporal interval from {surgery_type}. "
        "Assess the entire interval on the following five criteria, using an integer from 1 to 5 for each:\n"
        "- depth_perception: judgment of spatial relationships and distances\n"
        "- bimanual_dexterity: coordination of both hands and instruments\n"
        "- efficiency: economy and fluency of motion and workflow\n"
        "- tissue_handling: care and appropriateness when manipulating tissue\n"
        "- case_difficulty: overall technical difficulty of the case or interval\n\n"
        "Use exactly these score keys: depth_perception, bimanual_dexterity, efficiency, tissue_handling, case_difficulty. "
        "Each value must be an integer from 1 to 5. "
        "Assign each score independently from the current interval; any example numbers shown elsewhere are illustrative only and should not be copied. "
        "Do not add a total score, explanations, markdown, or extra keys."
    ),
}


def _annotations_root(source: Path) -> Path | None:
    """Return the ``Annotations`` directory if the standard subfolder layout exists.

    Layout A: ``{source}/Annotations/{{Action,Phase,...}}/``

    Layout B: ``source`` is already ``.../Annotations`` (contains ``Action/``, ``Phase/``, …).

    Otherwise ``None`` — caller uses flat ``{source}/*.csv`` (legacy).
    """
    if (source / "Annotations" / "Action").is_dir():
        return source / "Annotations"
    if (source / "Action").is_dir() and (source / "Phase").is_dir():
        return source
    return None


def _action_dir(source: Path) -> Path:
    """Directory that holds ``*_Annotation_Action*.csv`` (for discovery)."""
    ann = _annotations_root(source)
    if ann is not None:
        return ann / "Action"
    return source


def _subdir_csv_path(ann_root: Path | None, source: Path, subdir: str, filename: str) -> Path:
    if ann_root is not None:
        return ann_root / subdir / filename
    return source / filename


def _resolve_csv_prefer_simple(
    ann_root: Path | None,
    source: Path,
    subdir: str,
    video_id: str,
    base: str,
    *,
    detailed_suffix: str = "_Detailed",
) -> Path:
    """Pick ``{base}.csv`` if present, else ``{base}{detailed_suffix}.csv``."""
    simple = f"{video_id}_{base}.csv"
    detailed = f"{video_id}_{base}{detailed_suffix}.csv"
    a = _subdir_csv_path(ann_root, source, subdir, simple)
    if a.is_file():
        return a
    b = _subdir_csv_path(ann_root, source, subdir, detailed)
    if b.is_file():
        return b
    return a


def _discover_videos(source_dir: Path) -> list[str]:
    """Return sorted Hei-CholeXX stems that have an Action annotation CSV."""
    pat = re.compile(r"^(Hei-Chole\d+)_Annotation_Action(?:_Detailed)?\.csv$")
    found: set[str] = set()
    adir = _action_dir(source_dir)
    if not adir.is_dir():
        return []
    for p in adir.iterdir():
        if not p.is_file():
            continue
        m = pat.match(p.name)
        if m:
            found.add(m.group(1))
    return sorted(found)


def _read_dense_frame_csv(path: Path) -> dict[int, list[int]]:
    """Map frame_index -> list of int columns after frame (rest of row)."""
    out: dict[int, list[int]] = {}
    text = path.read_text(encoding="utf-8-sig").splitlines()
    for line in text:
        line = line.strip()
        if not line:
            continue
        parts = [int(x.strip()) for x in line.split(",")]
        frame = parts[0]
        out[frame] = parts[1:]
    return out


def _read_skill_row(path: Path) -> dict[str, int]:
    """Parse one line 'v1,v2,v3,v4,v5' into SKILL_KEYS -> int."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty skill file: {path}")
    vals = [int(x.strip()) for x in lines[0].split(",")]
    if len(vals) != len(SKILL_KEYS):
        raise ValueError(f"Expected {len(SKILL_KEYS)} skill values in {path}, got {len(vals)}")
    return {k: v for k, v in zip(SKILL_KEYS, vals)}


def _phase_id_at_frame(phase_by_f: dict[int, list[int]], frame: int) -> int | None:
    row = phase_by_f.get(frame)
    if not row or len(row) < 1:
        return None
    return int(row[0])


def _phase_label_at_frame(phase_by_f: dict[int, list[int]], frame: int) -> str | None:
    pid = _phase_id_at_frame(phase_by_f, frame)
    if pid is None or not (0 <= pid < len(PHASE_NAMES)):
        return None
    return PHASE_NAMES[pid]


def _frame_span_to_interval_seconds(f0: int, f1: int, fps: int) -> tuple[int, int]:
    """Map inclusive frame span to inclusive 1 Hz second indices (CVS / stem = sec * fps)."""
    if f1 < f0:
        f0, f1 = f1, f0
    t0 = 0 if f0 <= 0 else math.ceil(f0 / fps)
    t1 = math.floor(f1 / fps)
    if t1 < t0:
        t1 = t0
    return t0, t1


def _longest_run_frames_for_phase_id(
    phase_by_f: dict[int, list[int]], target_pid: int
) -> tuple[int, int] | None:
    """Longest contiguous frame run (by dense frame index) where phase id == target_pid."""
    if not phase_by_f:
        return None
    fmin, fmax = min(phase_by_f), max(phase_by_f)
    best: tuple[int, int] | None = None
    best_len = 0
    run_start: int | None = None
    run_end = fmin
    for f in range(fmin, fmax + 1):
        row = phase_by_f.get(f)
        pid = int(row[0]) if row and len(row) >= 1 else -1
        if pid == target_pid:
            if run_start is None:
                run_start = f
            run_end = f
        else:
            if run_start is not None:
                ln = run_end - run_start + 1
                if ln > best_len:
                    best_len = ln
                    best = (run_start, run_end)
            run_start = None
    if run_start is not None:
        ln = run_end - run_start + 1
        if ln > best_len:
            best = (run_start, run_end)
    return best


def _cvs_skill_media_items(
    frames_prefix: str,
    video_id: str,
    t0: int,
    t1: int,
    video_fps: int,
) -> list[dict[str, Any]]:
    """Two endpoint images (or single primary if t0==t1), matching Cholec80-CVS roles."""
    f0 = t0 * video_fps
    f1 = t1 * video_fps
    rel0 = _frame_media_path(frames_prefix, video_id, f0)
    rel1 = _frame_media_path(frames_prefix, video_id, f1)
    if t0 == t1:
        return [
            {
                "kind": "image",
                "role": "primary",
                "path": rel0,
                "mime_type": "image/jpeg",
                "frame_index": f0,
                "second_index": t0,
                "timestamp_sec": float(t0),
            }
        ]
    return [
        {
            "kind": "image",
            "role": "interval_start",
            "path": rel0,
            "mime_type": "image/jpeg",
            "frame_index": f0,
            "second_index": t0,
            "timestamp_sec": float(t0),
        },
        {
            "kind": "image",
            "role": "interval_end",
            "path": rel1,
            "mime_type": "image/jpeg",
            "frame_index": f1,
            "second_index": t1,
            "timestamp_sec": float(t1),
        },
    ]


def _frame_media_path(frames_prefix: str, video_id: str, frame_index: int) -> str:
    stem = f"{frame_index:06d}"
    return f"{frames_prefix.rstrip('/')}/{video_id}/frame_{stem}.jpg"


def _interval_jpegs_exist(
    *,
    output_root: Path,
    frames_prefix: str,
    video_id: str,
    t0: int,
    t1: int,
    video_fps: int,
) -> bool:
    for s in range(t0, t1 + 1):
        rel = _frame_media_path(frames_prefix, video_id, s * video_fps)
        if not (output_root / rel).is_file():
            return False
    return True


def _maybe_require_frame(
    *,
    output_root: Path,
    rel_path: str,
    require: bool,
) -> bool:
    """Return True if row should be kept (file exists or not required)."""
    if not require:
        return True
    full = output_root / rel_path
    return full.is_file()


def _emit_frame_tasks(
    *,
    video_id: str,
    split: str,
    action_by_f: dict[int, list[int]],
    phase_by_f: dict[int, list[int]],
    inst_by_f: dict[int, list[int]],
    writers: dict[str, TextIO],
    frames_prefix: str,
    video_fps: int,
    require_frames: bool,
    output_root: Path,
) -> dict[str, int]:
    """Append frame-task JSONL lines: **static** one ``primary`` image per row (CholecT50-style)."""
    counts = {t: 0 for t in FRAME_TASKS}

    # Union of frames present in any table, then 1 Hz sample
    all_frames = set(action_by_f) | set(phase_by_f) | set(inst_by_f)
    sampled = sorted(f for f in all_frames if f >= 0 and f % video_fps == 0)

    for frame in sampled:
        rel = _frame_media_path(frames_prefix, video_id, frame)
        if not _maybe_require_frame(
            output_root=output_root, rel_path=rel, require=require_frames
        ):
            continue

        ts = float(frame) / float(video_fps) if video_fps else float(frame)
        media: list[dict[str, Any]] = [
            {
                "kind": "image",
                "role": "primary",
                "path": rel,
                "mime_type": "image/jpeg",
                "frame_index": frame,
                "timestamp_sec": ts,
            }
        ]

        def _meta(task_name: str, level: str, **extra: Any) -> dict[str, Any]:
            out: dict[str, Any] = {
                "dataset": "heichole",
                "task": task_name,
                "task_level": level,
                "split": split,
                "video_id": video_id,
                "frame_id": frame,
                "surgery_type": "laparoscopic cholecystectomy",
            }
            out.update(extra)
            return out

        # --- phase ---
        if frame in phase_by_f:
            row = phase_by_f[frame]
            if len(row) >= 1:
                pid = int(row[0])
            else:
                pid = -1
            if 0 <= pid < len(PHASE_NAMES):
                phase_answer = PHASE_NAMES[pid]
                rec = {
                    "id": f"heichole-phase_recognition-{split}-{video_id}-{frame:06d}",
                    "answer": phase_answer,
                    "media": media,
                    "metadata": _meta("phase_recognition", TASK_LEVEL_PHASE_ACTION),
                }
                writers["phase_recognition"].write(
                    json.dumps(rec, ensure_ascii=False) + "\n"
                )
                counts["phase_recognition"] += 1

        # --- action (multi-label) ---
        if frame in action_by_f:
            bits = action_by_f[frame]
            if len(bits) >= 4:
                active = [
                    ACTION_NAMES[i]
                    for i in range(4)
                    if bits[i] == 1
                ]
                ans = active  # list; empty list means no action visible
                rec = {
                    "id": f"heichole-action_recognition-{split}-{video_id}-{frame:06d}",
                    "answer": ans,
                    "media": media,
                    "metadata": _meta("action_recognition", TASK_LEVEL_PHASE_ACTION),
                }
                writers["action_recognition"].write(
                    json.dumps(rec, ensure_ascii=False) + "\n"
                )
                counts["action_recognition"] += 1

        # --- instrument (multi-label, first 7 bits) ---
        if frame in inst_by_f:
            bits = inst_by_f[frame]
            if len(bits) >= 7:
                active = [
                    TOOL_NAMES[i]
                    for i in range(7)
                    if bits[i] == 1
                ]
                ans = active  # list; empty list means no instrument visible
                ph = _phase_label_at_frame(phase_by_f, frame)
                rec = {
                    "id": f"heichole-tool_detection-{split}-{video_id}-{frame:06d}",
                    "answer": ans,
                    "media": media,
                    "metadata": _meta("tool_detection", TASK_LEVEL_TOOL,
                                      **{"phase_hint": ph} if ph else {}),
                }
                writers["tool_detection"].write(
                    json.dumps(rec, ensure_ascii=False) + "\n"
                )
                counts["tool_detection"] += 1

    return counts


def _emit_skill_task(
    *,
    video_id: str,
    split: str,
    task: str,
    answer: dict[str, int],
    frames_prefix: str,
    interval_start_sec: int,
    interval_end_sec: int,
    video_fps: int,
    output_root: Path,
    require_frames: bool,
) -> bool:
    """Write one skill row in **Cholec80-CVS shape**: endpoint JPEGs + interval + expand.

    Returns True if a line was written, False if skipped (e.g. ``--require-frames``).
    """
    t0, t1 = interval_start_sec, interval_end_sec
    if t1 < t0:
        t0, t1 = t1, t0
    if require_frames and not _interval_jpegs_exist(
        output_root=output_root,
        frames_prefix=frames_prefix,
        video_id=video_id,
        t0=t0,
        t1=t1,
        video_fps=video_fps,
    ):
        return False

    media = _cvs_skill_media_items(frames_prefix, video_id, t0, t1, video_fps)
    rec_id = f"heichole-{task}-{split}-{video_id}-t{t0}-{t1}"
    rec = {
        "id": rec_id,
        "answer": answer,
        "media": media,
        "metadata": {
            "dataset": "heichole",
            "task": task,
            "task_level": TASK_LEVEL_SKILL,
            "split": split,
            "video_id": video_id,
            "surgery_type": "laparoscopic cholecystectomy",
            "interval_start_sec": t0,
            "interval_end_sec": t1,
            "video_fps": video_fps,
            "expand_interval_media": True,
        },
    }
    out_dir = output_root / "heichole" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{task}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return True


def _export_labels_and_templates(output_root: Path) -> None:
    root = output_root / "heichole"
    labels_dir = root / "labels"
    tmpl_dir = root / "templates"
    labels_dir.mkdir(parents=True, exist_ok=True)
    tmpl_dir.mkdir(parents=True, exist_ok=True)

    write_unless_exists(labels_dir / "phase_recognition.txt", "\n".join(PHASE_NAMES) + "\n")
    write_unless_exists(labels_dir / "tool_detection.txt", "\n".join(TOOL_NAMES) + "\n")
    write_unless_exists(labels_dir / "action_recognition.txt", "\n".join(ACTION_NAMES) + "\n")
    # Skill tasks: placeholder so {labels} can list dimension names if templates change
    skill_label_txt = "\n".join(SKILL_KEYS) + "\n"
    for t in SKILL_TASKS:
        write_unless_exists(labels_dir / f"{t}.txt", skill_label_txt)

    for task, tpl in GOAL_TEMPLATES.items():
        write_unless_exists(tmpl_dir / f"{task}.txt", tpl.strip() + "\n")


def _truncate_skill_jsonls(output_root: Path, split: str) -> None:
    """Remove skill JSONLs before appending (fresh run per split)."""
    out_dir = output_root / "heichole" / split
    if not out_dir.is_dir():
        return
    for t in SKILL_TASKS:
        p = out_dir / f"{t}.jsonl"
        if p.exists():
            p.unlink()


def _sample_debug_records(records: list[dict], n: int = 5) -> list[dict]:
    """Pick up to n records with distinct answer values for a representative debug set."""
    seen: set = set()
    picks: list[dict] = []
    for r in records:
        key = json.dumps(r.get("answer"), sort_keys=True)
        if key not in seen:
            seen.add(key)
            picks.append(r)
        if len(picks) >= n:
            break
    return picks


def _write_debug_jsonl(src_path: Path, n: int = 5) -> None:
    """Read src_path, sample n diverse records, write {stem}_debug.jsonl alongside."""
    records = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    picks = _sample_debug_records(records, n)
    debug_path = src_path.with_name(src_path.stem + "_debug.jsonl")
    with debug_path.open("w", encoding="utf-8") as f:
        for r in picks:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Wrote {debug_path.name}: {len(picks)} records (debug)")



def main() -> int:
    parser = argparse.ArgumentParser(description="HeiChole CSV → unified JSONL under data/heichole/")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("heichole"),
        help=(
            "Dataset root (e.g. data/heichole) with Annotations/Action|Phase|Instrument|Skill/ "
            "or a flat folder of Hei-Chole*_*.csv (legacy)"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data"),
        help="Usually 'data' (creates heichole/ underneath)",
    )
    parser.add_argument(
        "--frames-path-prefix",
        default="heichole/frames",
        help="Relative path prefix inside output-root for JPEGs",
    )
    parser.add_argument("--video-fps", type=int, default=VIDEO_FPS_DEFAULT)
    parser.add_argument(
        "--require-frames",
        action="store_true",
        help="Skip a frame row if the expected JPEG is missing (skill rows check whole interval)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Also write {task}_debug.jsonl for the test split only",
    )
    args = parser.parse_args()
    source: Path = args.source_dir.resolve()
    output_root: Path = args.output_root.resolve()
    if not source.is_dir():
        print(f"Source dir not found: {source}", file=sys.stderr)
        return 1

    ann_root = _annotations_root(source)

    videos = _discover_videos(source)
    if not videos:
        print(
            f"No Hei-Chole*_Annotation_Action*.csv under {_action_dir(source)}",
            file=sys.stderr,
        )
        return 1

    _export_labels_and_templates(output_root)
    print(f"  Wrote labels + templates under {output_root / 'heichole'}")

    fp = args.frames_path_prefix.strip().rstrip("/")

    for split in ("train", "test"):
        # Fixed SurgKnowBench split: odd positions of the sorted video list → test.
        split_vids = [v for i, v in enumerate(videos) if (i % 2 == 1) == (split == "test")]
        print(f"  Split={split}: {len(split_vids)} videos")

        total_counts: dict[str, int] = {t: 0 for t in FRAME_TASKS + SKILL_TASKS}
        out_dir = output_root / "heichole" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        _truncate_skill_jsonls(output_root, split)
        frame_writers: dict[str, TextIO] = {
            t: (out_dir / f"{t}.jsonl").open("w", encoding="utf-8") for t in FRAME_TASKS
        }
        try:
            for video_id in split_vids:
                action_p = _resolve_csv_prefer_simple(
                    ann_root, source, "Action", video_id, "Annotation_Action"
                )
                phase_p = _subdir_csv_path(
                    ann_root, source, "Phase", f"{video_id}_Annotation_Phase.csv"
                )
                inst_p = _resolve_csv_prefer_simple(
                    ann_root, source, "Instrument", video_id, "Annotation_Instrument"
                )
                for p, label in ((action_p, "action"), (phase_p, "phase"), (inst_p, "instrument")):
                    if not p.is_file():
                        print(f"  Warning: missing {label} CSV for {video_id}: {p}", file=sys.stderr)

                action_by_f = _read_dense_frame_csv(action_p) if action_p.is_file() else {}
                phase_by_f = _read_dense_frame_csv(phase_p) if phase_p.is_file() else {}
                inst_by_f = _read_dense_frame_csv(inst_p) if inst_p.is_file() else {}

                cts = _emit_frame_tasks(
                    video_id=video_id,
                    split=split,
                    action_by_f=action_by_f,
                    phase_by_f=phase_by_f,
                    inst_by_f=inst_by_f,
                    writers=frame_writers,
                    frames_prefix=fp,
                    video_fps=args.video_fps,
                    require_frames=args.require_frames,
                    output_root=output_root,
                )
                for k, v in cts.items():
                    total_counts[k] += v

                # Skill rows: Cholec80-CVS-style interval + endpoints (same frame tree as frame tasks).
                all_frames_union = set(action_by_f) | set(phase_by_f) | set(inst_by_f)
                max_f = max(all_frames_union) if all_frames_union else 0
                full_t0, full_t1 = _frame_span_to_interval_seconds(0, max_f, args.video_fps)

                skill_jobs: list[tuple[str, Path, int, int]] = [
                    (
                        "skill_assessment",
                        _subdir_csv_path(ann_root, source, "Skill", f"{video_id}_Skill.csv"),
                        full_t0,
                        full_t1,
                    ),
                ]
                calot_run = _longest_run_frames_for_phase_id(phase_by_f, 1)
                if calot_run:
                    c0, c1 = calot_run
                    ct0, ct1 = _frame_span_to_interval_seconds(c0, c1, args.video_fps)
                    skill_jobs.append(
                        (
                            "calot_skill_assessment",
                            _subdir_csv_path(
                                ann_root, source, "Skill", f"{video_id}_Calot_Skill.csv"
                            ),
                            ct0,
                            ct1,
                        )
                    )
                else:
                    print(
                        f"  Warning: no contiguous phase-1 (Calot) span for {video_id}; "
                        f"skip calot_skill_assessment",
                        file=sys.stderr,
                    )
                dis_run = _longest_run_frames_for_phase_id(phase_by_f, 3)
                if dis_run:
                    d0, d1 = dis_run
                    dt0, dt1 = _frame_span_to_interval_seconds(d0, d1, args.video_fps)
                    skill_jobs.append(
                        (
                            "dissection_skill_assessment",
                            _subdir_csv_path(
                                ann_root, source, "Skill", f"{video_id}_Dissection_Skill.csv"
                            ),
                            dt0,
                            dt1,
                        )
                    )
                else:
                    print(
                        f"  Warning: no contiguous phase-3 (gallbladder dissection) span for {video_id}; "
                        f"skip dissection_skill_assessment",
                        file=sys.stderr,
                    )

                for task, csv_path, st0, st1 in skill_jobs:
                    if not csv_path.is_file():
                        print(f"  Warning: missing {task} CSV for {video_id}: {csv_path}", file=sys.stderr)
                        continue
                    try:
                        ans = _read_skill_row(csv_path)
                    except (ValueError, OSError) as e:
                        print(f"  Warning: skip {csv_path}: {e}", file=sys.stderr)
                        continue
                    if _emit_skill_task(
                        video_id=video_id,
                        split=split,
                        task=task,
                        answer=ans,
                        frames_prefix=fp,
                        interval_start_sec=st0,
                        interval_end_sec=st1,
                        video_fps=args.video_fps,
                        output_root=output_root,
                        require_frames=args.require_frames,
                    ):
                        total_counts[task] += 1
                    elif args.require_frames:
                        print(
                            f"  Warning: skip {task} for {video_id} (missing JPEGs in interval {st0}–{st1}s)",
                            file=sys.stderr,
                        )

                print(f"  {video_id}: frame rows phase={cts['phase_recognition']} "
                      f"action={cts['action_recognition']} tool={cts['tool_detection']}")
        finally:
            for fh in frame_writers.values():
                fh.close()

        print("  Totals:", ", ".join(f"{k}={v}" for k, v in sorted(total_counts.items())))

        if args.debug and split == "test":
            for t in FRAME_TASKS + SKILL_TASKS:
                p = out_dir / f"{t}.jsonl"
                if p.exists() and p.stat().st_size > 0:
                    _write_debug_jsonl(p)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
