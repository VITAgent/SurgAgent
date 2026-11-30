"""Convert dataset annotation JSONL into case-record KB chunks.

One chunk is produced per ``(dataset, task, video_id, consecutive-identical-label group)``
for frame-level tasks, or per row for interval-level tasks. Consecutive frames with the same
label are collapsed into a single interval record. Structured labels are converted into short
natural-language transcripts suitable for retrieval and embedding.

By default this script follows the **current benchmark scope** rather than every JSONL found
under ``data/``. Datasets without the requested split/task JSONL files are reported and
skipped cleanly.

Output JSONL rows carry ``VideoContent``-compatible fields (``url``, ``start_sec``,
``end_sec``, ``transcript``, ``frame_ids``) and are ingested via
``scripts/ingest_legacy_kb.py`` as ``case_record`` chunks.

Relative paths are resolved against the repository root, so the script can be
run from any working directory.

Examples:
    # Dry-run on at most 5 videos per frame-level task / 5 rows per interval task
    python scripts/knowledge_base/build_dataset_chunks.py --limit 5 --dry-run

    # Full run for the current benchmark scope
    python scripts/knowledge_base/build_dataset_chunks.py \\
        --output-dir raw_data/knowledge_base/chunks/case_record
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Case records are built from training annotations only.
CASE_RECORD_SPLIT = "train"

# ---------------------------------------------------------------------------
# Answer normalisation (used as deduplication key)
# ---------------------------------------------------------------------------

TRIPLET_RE = re.compile(r"<([^,>]+),\s*([^,>]+),\s*([^>]+)>")

CURRENT_SCOPE_DATASET_TO_TASKS: dict[str, list[str]] = {
    "cholect50": ["tool_detection", "triplet_detection"],
    "pitvis": ["tool_detection", "phase_recognition"],
    "cataracts": ["tool_detection"],
    "autolaparo": ["tool_detection", "phase_recognition"],
    "grasp": ["tool_detection", "phase_recognition"],
    "cataract-101": ["phase_recognition"],
    "cholec80": ["phase_recognition"],
    "heico": ["phase_recognition"],
    "multibypass140": ["phase_recognition"],
    "cholec80-CVS": ["cvs_assessment"],
    "heichole": [
        "skill_assessment",
        "calot_skill_assessment",
        "dissection_skill_assessment",
    ],
}

_PROCEDURE_ALIASES: tuple[tuple[str, str], ...] = (
    ("cholecyst", "cholecystectomy"),
    ("cataract", "cataract surgery"),
    ("pituitary", "pituitary surgery"),
    ("prostatect", "radical prostatectomy"),
    ("hysterectomy", "laparoscopic hysterectomy"),
    ("colorectal", "colorectal surgery"),
    ("bypass", "roux-en-y gastric bypass"),
)


def _answer_key(answer: Any) -> Any:
    """Return a hashable, order-insensitive key for an answer value."""
    if isinstance(answer, list):
        return frozenset(str(a).strip().lower() for a in answer)
    if isinstance(answer, dict):
        return frozenset((k, str(v)) for k, v in answer.items())
    if isinstance(answer, str):
        return answer.strip().lower()
    return str(answer)


def _slugify_dataset(dataset: str) -> str:
    return dataset.lower().replace("-", "_")


def _normalise_procedure(meta: dict[str, Any]) -> str:
    surgery = str(meta.get("surgery_type", "unknown")).strip().lower()
    if not surgery:
        return "unknown"
    for needle, canonical in _PROCEDURE_ALIASES:
        if needle in surgery:
            return canonical
    return surgery


# ---------------------------------------------------------------------------
# Natural language description templates per task
# ---------------------------------------------------------------------------


def _describe_tool_detection(answer: Any, meta: dict) -> str:
    tools = sorted(str(a).strip() for a in answer) if isinstance(answer, list) else [str(answer)]
    tools_str = ", ".join(tools) if tools else "no instruments"
    surgery = meta.get("surgery_type", "surgery")
    phase = meta.get("phase_hint", "")
    phase_str = f" during the {phase} phase" if phase else ""
    return f"During {surgery}{phase_str}, the following surgical instruments are visible: {tools_str}."


def _describe_phase_recognition(answer: Any, meta: dict) -> str:
    phase = str(answer).strip() if answer else "unknown"
    surgery = meta.get("surgery_type", "surgery")
    return f"This frame shows the {phase} phase of {surgery}."


def _describe_triplet_detection(answer: Any, meta: dict) -> str:
    triplets = answer if isinstance(answer, list) else [str(answer)]
    parsed: list[str] = []
    for t in triplets:
        m = TRIPLET_RE.match(str(t).strip())
        if m:
            tool, verb, target = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            parsed.append(f"{tool} {verb} {target}")
        else:
            parsed.append(str(t).strip())
    actions_str = "; ".join(parsed) if parsed else "no actions"
    surgery = meta.get("surgery_type", "surgery")
    phase = meta.get("phase_hint", "")
    phase_str = f" during the {phase} phase" if phase else ""
    return f"Observed surgical action(s){phase_str} in {surgery}: {actions_str}."


def _describe_action_recognition(answer: Any, meta: dict) -> str:
    actions = sorted(str(a).strip() for a in answer) if isinstance(answer, list) else [str(answer)]
    actions_str = ", ".join(actions) if actions else "no actions"
    surgery = meta.get("surgery_type", "surgery")
    phase = meta.get("phase_hint", "")
    phase_str = f" during the {phase} phase" if phase else ""
    return f"Surgical actions observed{phase_str} in {surgery}: {actions_str}."


def _describe_cvs_assessment(answer: Any, meta: dict) -> str:
    if not isinstance(answer, dict):
        return f"Critical View of Safety assessment: {answer}."
    c1, c2, c3 = int(answer.get("c1", 0)), int(answer.get("c2", 0)), int(answer.get("c3", 0))
    _level = {0: "not", 1: "partially", 2: "fully"}
    c1_text = f"hepatocystic triangle {_level.get(c1, 'partially')} cleared (c1={c1}/2)"
    c2_text = f"two-structure rule {_level.get(c2, 'partially')} confirmed (c2={c2}/2)"
    c3_text = f"cystic plate {_level.get(c3, 'partially')} exposed (c3={c3}/2)"
    return f"Critical View of Safety assessment for cholecystectomy: {c1_text}, {c2_text}, {c3_text}."


def _describe_skill(answer: Any, prefix: str, meta: dict) -> str:
    if not isinstance(answer, dict):
        return f"{prefix}Skill assessment: {answer}."
    score_map = {
        "depth_perception": "depth perception",
        "bimanual_dexterity": "bimanual dexterity",
        "efficiency": "efficiency",
        "tissue_handling": "tissue handling",
        "case_difficulty": "case difficulty",
    }
    parts = [f"{score_map.get(k, k)} {v}/5" for k, v in answer.items() if k in score_map]
    return f"{prefix}Surgical skill scores: {', '.join(parts)}."


def _describe_skill_assessment(answer: Any, meta: dict) -> str:
    return _describe_skill(answer, "", meta)


def _describe_calot_skill(answer: Any, meta: dict) -> str:
    return _describe_skill(answer, "Calot triangle dissection — ", meta)


def _describe_dissection_skill(answer: Any, meta: dict) -> str:
    return _describe_skill(answer, "Gallbladder dissection — ", meta)


# Map task name → (describe_fn, quality, is_interval_level)
_TASK_CONFIG: dict[str, tuple[Any, float, bool]] = {
    "tool_detection": (_describe_tool_detection, 0.90, False),
    "phase_recognition": (_describe_phase_recognition, 0.90, False),
    "triplet_detection": (_describe_triplet_detection, 0.90, False),
    "action_recognition": (_describe_action_recognition, 0.90, False),
    "cvs_assessment": (_describe_cvs_assessment, 0.95, True),
    "skill_assessment": (_describe_skill_assessment, 0.95, True),
    "calot_skill_assessment": (_describe_calot_skill, 0.95, True),
    "dissection_skill_assessment": (_describe_dissection_skill, 0.95, True),
}


# ---------------------------------------------------------------------------
# Record builders
# ---------------------------------------------------------------------------


def _primary_media(media: list[dict]) -> dict:
    for m in media:
        if m.get("role") == "primary":
            return m
    return media[0] if media else {}


def _interval_start_media(media: list[dict]) -> dict:
    for m in media:
        if m.get("role") == "interval_start":
            return m
    return media[0] if media else {}


def _interval_end_media(media: list[dict]) -> dict:
    for m in media:
        if m.get("role") == "interval_end":
            return m
    return media[-1] if media else {}


def _frame_level_interval_to_record(
    rows: list[dict],
    task: str,
    dataset: str,
    quality: float,
    describe_fn: Any,
) -> dict[str, Any]:
    """Build one annotation record from a group of consecutive same-label frames."""
    first, last = rows[0], rows[-1]
    meta = first.get("metadata", {})
    answer = first.get("answer")

    transcript = describe_fn(answer, meta)

    first_media = _primary_media(first.get("media", []))
    last_media = _primary_media(last.get("media", []))
    url = first_media.get("path", "")
    start_sec = float(first_media.get("timestamp_sec", 0.0))
    end_sec = float(last_media.get("timestamp_sec", start_sec))

    frame_ids = [str(r.get("metadata", {}).get("frame_id", "")) for r in rows]

    procedure = _normalise_procedure(meta)
    phase: list[str] = []
    if task == "phase_recognition" and isinstance(answer, str):
        phase = [answer.strip().lower()]
    elif meta.get("phase_hint"):
        phase = [str(meta["phase_hint"]).lower()]

    return {
        "url": url,
        "start_sec": round(start_sec, 3),
        "end_sec": round(end_sec, 3),
        "transcript": transcript,
        "frame_ids": frame_ids,
        "procedure": procedure,
        "phase": phase,
        "dataset": dataset,
        "task": task,
        "video_id": meta.get("video_id"),
        "split": CASE_RECORD_SPLIT,
        "labels": answer,
        "quality": quality,
    }


def _interval_level_row_to_record(
    row: dict,
    task: str,
    dataset: str,
    quality: float,
    describe_fn: Any,
) -> dict[str, Any]:
    """Build one annotation record from an already-interval-level task row."""
    meta = row.get("metadata", {})
    answer = row.get("answer")
    transcript = describe_fn(answer, meta)

    media = row.get("media", [])
    start_m = _interval_start_media(media)
    end_m = _interval_end_media(media)
    url = start_m.get("path", "")
    start_sec = float(start_m.get("timestamp_sec", 0.0))
    end_sec = float(end_m.get("timestamp_sec", start_sec))
    frame_ids = [str(m.get("frame_index", "")) for m in media]

    procedure = _normalise_procedure(meta)

    return {
        "url": url,
        "start_sec": round(start_sec, 3),
        "end_sec": round(end_sec, 3),
        "transcript": transcript,
        "frame_ids": frame_ids,
        "procedure": procedure,
        "phase": [],
        "dataset": dataset,
        "task": task,
        "video_id": meta.get("video_id"),
        "split": CASE_RECORD_SPLIT,
        "labels": answer,
        "quality": quality,
    }


# ---------------------------------------------------------------------------
# Deduplication engine (frame-level tasks only)
# ---------------------------------------------------------------------------


def _deduplicate_frames(rows: list[dict]) -> list[list[dict]]:
    """Group consecutive frames with identical answers into intervals.

    Rows must all belong to one video and be pre-sorted by frame_id.
    """
    if not rows:
        return []
    intervals: list[list[dict]] = []
    current: list[dict] = [rows[0]]
    current_key = _answer_key(rows[0].get("answer"))
    for row in rows[1:]:
        key = _answer_key(row.get("answer"))
        if key == current_key:
            current.append(row)
        else:
            intervals.append(current)
            current = [row]
            current_key = key
    intervals.append(current)
    return intervals


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _read_task_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, records: list[dict], *, dry_run: bool) -> int:
    if dry_run:
        return len(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records)


def write_stats(path: Path, stats: dict, *, dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Core per-task processor
# ---------------------------------------------------------------------------


def process_task(
    rows: list[dict],
    task: str,
    dataset: str,
    is_interval_level: bool,
    quality: float,
    describe_fn: Any,
    limit: int | None,
) -> tuple[list[dict], dict]:
    records: list[dict] = []
    stats: dict = {"rows_read": len(rows), "intervals_written": 0}

    if is_interval_level:
        task_records = [
            _interval_level_row_to_record(row, task, dataset, quality, describe_fn)
            for row in rows
        ]
        if limit is not None:
            task_records = task_records[:limit]
        records.extend(task_records)
    else:
        # Group rows by video_id
        by_video: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            vid = str(row.get("metadata", {}).get("video_id", "unknown"))
            by_video[vid].append(row)

        video_ids = sorted(by_video.keys())
        if limit is not None:
            video_ids = video_ids[:limit]

        for vid in video_ids:
            vid_rows = sorted(
                by_video[vid], key=lambda r: r.get("metadata", {}).get("frame_id", 0)
            )
            for interval_rows in _deduplicate_frames(vid_rows):
                records.append(
                    _frame_level_interval_to_record(
                        interval_rows, task, dataset, quality, describe_fn
                    )
                )

    stats["intervals_written"] = len(records)
    return records, stats


# ---------------------------------------------------------------------------
# Per-dataset processors
# ---------------------------------------------------------------------------


def _run_dataset(
    split_dir: Path,
    dataset: str,
    tasks: list[str],
    limit: int | None,
) -> tuple[list[dict], dict]:
    all_records: list[dict] = []
    task_stats: dict[str, dict[str, Any]] = {}
    missing_tasks: list[str] = []

    for task in tasks:
        cfg = _TASK_CONFIG.get(task)
        if cfg is None:
            print(f"  [{dataset}] Unknown task '{task}', skipping.", file=sys.stderr)
            missing_tasks.append(task)
            continue
        describe_fn, quality, is_interval = cfg
        rows = _read_task_jsonl(split_dir / f"{task}.jsonl")
        if not rows:
            print(f"  [{dataset}/{task}] No rows found, skipping.", file=sys.stderr)
            missing_tasks.append(task)
            continue
        records, stats = process_task(rows, task, dataset, is_interval, quality, describe_fn, limit)
        all_records.extend(records)
        task_stats[task] = stats
        print(
            f"  [{dataset}/{task}] {stats['rows_read']} rows → {stats['intervals_written']} intervals",
            file=sys.stderr,
        )

    return all_records, {
        "requested_tasks": tasks,
        "completed_tasks": sorted(task_stats.keys()),
        "missing_tasks": missing_tasks,
        "task_stats": task_stats,
        "intervals_written": len(all_records),
    }


# ---------------------------------------------------------------------------
# Argument parser and entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert surgical dataset training annotations into per-interval "
            "case-record JSONL for KB ingest."
        )
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help=(
            "Root of the data directory (contains cholect50/, heichole/, etc.); "
            "relative paths are resolved against the repository root"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="raw_data/knowledge_base/chunks/case_record",
        help=(
            "Directory to write *_chunks.jsonl and build_stats.json; relative "
            "paths are resolved against the repository root"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help=(
            "For frame-level tasks: process at most N videos. "
            "For interval-level tasks: keep at most N records."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Print stats only; do not write files")
    return parser


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str).expanduser()
    return p if p.is_absolute() else (_REPO_ROOT / p).resolve()


def run(args: argparse.Namespace) -> None:
    data_root = _resolve_path(args.data_root)
    output_dir = _resolve_path(args.output_dir)

    requested = CURRENT_SCOPE_DATASET_TO_TASKS

    combined_stats: dict[str, Any] = {
        "scope": "current",
        "split": CASE_RECORD_SPLIT,
        "limit": args.limit,
        "datasets": {},
    }

    for dataset, tasks in requested.items():
        split_dir = data_root / dataset / CASE_RECORD_SPLIT
        out_name = f"{_slugify_dataset(dataset)}_chunks.jsonl"

        print(
            f"[{dataset}] Processing {len(tasks)} task(s) from split={CASE_RECORD_SPLIT!r}...",
            file=sys.stderr,
        )
        records, stats = _run_dataset(
            split_dir,
            dataset,
            tasks,
            limit=args.limit,
        )
        output_file: str | None = None
        n = 0
        if records:
            n = write_jsonl(output_dir / out_name, records, dry_run=args.dry_run)
            output_file = out_name
            print(f"[{dataset}] Total: {n} annotation intervals written.", file=sys.stderr)
        else:
            print(f"[{dataset}] No records written.", file=sys.stderr)

        combined_stats["datasets"][dataset] = {
            **stats,
            "output_file": output_file,
            "records_written": n,
        }

    write_stats(output_dir / "build_stats.json", combined_stats, dry_run=args.dry_run)

    if args.dry_run:
        print("\n--- DRY RUN STATS ---")
        print(json.dumps(combined_stats, indent=2))
    else:
        print(f"\nOutput written to: {output_dir}", file=sys.stderr)


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
