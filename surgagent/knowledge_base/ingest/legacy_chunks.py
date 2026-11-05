"""Loader for pre-segmented case-record + tutorial-video chunks (issue #121).

Reads the JSONL files produced under
``raw_data/knowledge_base/chunks/{case_record,tutorial_video}/`` on
b306dd11's shared workspace, resolves the per-chunk frame paths against
the canonical ``data/`` (case_record) or ``raw_data/`` (tutorial_video)
trees, and yields Abdullah-shape item dicts ready for
``embed_legacy_text`` and ``append_to_index``.

Design choices (per advisor + #121 spec):

* Text-only retrieval: the transcript is the embedding key. Frame paths
  ride along in the payload as ``image_paths`` (plural) for the agent's
  downstream visual reasoning -- they are NOT embedded.
* Each chunk → one item dict → one Qdrant point. Multi-frame is captured
  by ``image_paths`` (list), an extension of Abdullah's ``image_path``
  (singular, used for PDF table chunks).
* Frame path resolution differs by source:
    - case_record: ``frame_ids`` are integer indices; full path =
      ``data_root/<url-parent>/<int(fid):06d>.<ext-from-url>``.
    - tutorial_video: ``frame_ids`` are already repo-relative paths;
      full path = ``repo_root / fid``.
* Chunks with zero resolvable frames are dropped (no visual evidence to
  surface).
* No dedup at the loader -- transcripts can legitimately repeat across
  adjacent case_record chunks (Abdullah disables dedup for the existing
  ``cholect50_case_library`` source for the same reason; see
  ``staged_pipeline.py`` ~line 1450).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Source ids -- match Abdullah's `source_id` convention (lowercase snake_case
# with a project-prefix). These names will appear in Qdrant payloads and the
# stage5_embeddings/<source_id>/ directory layout.
# ---------------------------------------------------------------------------
CASE_RECORD_SOURCE_ID = "case_record"
TUTORIAL_VIDEO_SOURCE_ID = "tutorial_video"


## Interval-level case_record tasks: original task data has 2 media items
## (start + end). The loader resolves ALL on-disk frames in [start_id, end_id]
## and stores the full list -- subsampling happens at retrieve time
## (qdrant_kb.retrieve takes video_frames=N).
_INTERVAL_LEVEL_TASKS: frozenset[str] = frozenset(
    {
        "skill_assessment",
        "calot_skill_assessment",
        "dissection_skill_assessment",
        "cvs_assessment",
    }
)

## Drop chunks whose video interval is longer than this. tutorial_video has
## ~226 chunks (0.6%) with duration > 120s -- almost all are caption-segmentation
## defects (transcript with 19-59 words claiming 8-39 minute coverage; see #121
## audit). Removing them keeps the KB clean.
_MAX_CHUNK_DURATION_S: float = 120.0


@dataclass(frozen=True)
class LegacyChunk:
    """Normalized form of a single chunk after path resolution.

    ``image_paths`` semantics depends on the (source_type, task) pair, derived
    from a full audit of all 11 case_record datasets and the surglavi tutorial
    source against the original chunk contract:

    - **case_record + interval-level task** (assessment / cvs_assessment, 4
      task types total): TWO paths -- (start_url, end_reconstructed). The
      end frame's filename is reconstructed from ``url``'s template using
      ``frame_ids[-1]``. Mirrors what the original task data provides
      (media-per-row=2). cvs_assessment has 1 outlier with frame_ids=['0']
      that naturally degrades to a single-path chunk.
    - **case_record + frame-level task** (phase / tool / triplet / etc.):
      ONE path -- the ``url`` (first frame of the consecutive same-label
      group). The chunk's ``frame_ids`` here can be 1..4409 entries, but
      those are 1Hz indices spanning the whole same-label group, not
      additional canonical visual evidence.
    - **tutorial_video**: list of N paths from ``frame_ids`` (each entry
      is itself a repo-relative jpg path; N ranges 1..2346, median 12).
    """

    item_id: str
    source_id: str
    source_type: str  # "case_record" | "tutorial_video"
    text: str
    image_paths: list[str]  # absolute, existence-checked (len=1 for case_record)
    procedure: list[str]
    phase: list[str]
    dataset: str
    task: str | None
    start_sec: float
    end_sec: float
    quality: float
    extras: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _coerce_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    return []


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# case_record: ``frame_ids`` are integer indices, ``url`` points at the first
# frame and tells us the parent directory + file extension.
# ---------------------------------------------------------------------------


_DIGIT_RUN_RE = re.compile(r"\d+")
# Cache of parent-dir -> sorted [(frame_id_int, filename), ...]
# Avoids re-scanning per chunk (multibypass140 has 779 chunks across few dirs).
_FRAME_DIR_CACHE: dict[Path, tuple[tuple[int, str], ...]] = {}


def _list_frame_dir(parent: Path) -> tuple[tuple[int, str], ...]:
    """Return sorted (frame_id, filename) for every file in ``parent``.

    Frame id parsed from the rightmost digit run in the filename stem. Result
    is cached per directory.
    """
    if parent in _FRAME_DIR_CACHE:
        return _FRAME_DIR_CACHE[parent]
    out: list[tuple[int, str]] = []
    if parent.is_dir():
        for f in parent.iterdir():
            if not f.is_file():
                continue
            ms = list(_DIGIT_RUN_RE.finditer(f.stem))
            if not ms:
                continue
            try:
                out.append((int(ms[-1].group()), f.name))
            except ValueError:
                continue
        out.sort()
    cached: tuple[tuple[int, str], ...] = tuple(out)
    _FRAME_DIR_CACHE[parent] = cached
    return cached


def _frame_filename_template(url_filename: str, first_frame_id: str) -> tuple[str, str, int, str] | None:
    """Decompose a case_record URL filename into a frame-substitution template.

    Strategy: locate the LAST run of digits in the filename (= the frame
    portion + any leading video prefix that is itself digits, e.g.
    autolaparo's ``015001.jpg`` where 015 = video, 001 = frame). Then
    determine the frame-portion width by finding the LARGEST ``w`` such
    that ``first_frame_id.zfill(w) == url_digits[-w:]``.

    Returns ``(static_prefix, video_prefix, frame_width, static_suffix)``
    where the path for any other frame_id ``fid`` is::

        static_prefix + video_prefix + str(fid).zfill(frame_width) + static_suffix

    Returns ``None`` if the URL has no digit run or first_frame_id does
    not appear as a suffix of url_digits at any width.
    """
    digit_runs = list(re.finditer(r"\d+", url_filename))
    if not digit_runs:
        return None
    last = digit_runs[-1]
    static_prefix = url_filename[: last.start()]
    static_suffix = url_filename[last.end() :]
    url_digits = last.group()

    fid_str = str(first_frame_id)
    if not fid_str.isdigit():
        return None

    # Largest valid width: padded fid matches url_digits' suffix.
    width: int | None = None
    for w in range(len(fid_str), len(url_digits) + 1):
        if fid_str.zfill(w) == url_digits[-w:]:
            width = w
    if width is None:
        return None
    video_prefix = url_digits[:-width] if width <= len(url_digits) else ""
    return static_prefix, video_prefix, width, static_suffix


def _uniform_pick(items: list[Any], k: int) -> list[Any]:
    """Uniformly pick at most k items, preserving original order."""
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)
    # Linspace indices over [0, n-1]
    n = len(items)
    step = (n - 1) / (k - 1)
    idxs = sorted({int(round(i * step)) for i in range(k)})
    return [items[i] for i in idxs[:k]]


def _resolve_case_image_paths(
    url: str,
    frame_ids: list[Any],
    task: str | None,
    data_root: Path,
) -> list[str]:
    """Resolve image_paths for one case_record chunk.

    Per Jingpei's confirmed chunk design:
      * Each chunk represents a "label-run" — consecutive frames sharing
        the same GT label. The URL points to the *representative* frame
        for that run; ``frame_ids`` documents the run's span (metadata),
        not additional canonical visual evidence.
      * **Non-assessment tasks** (tool/phase/triplet/...) → return ONLY
        the URL frame. Matches training annotation format (1 ``primary``
        image per sample).
      * **Assessment tasks** (cvs_assessment + skill_assessment ×3) →
        target 4 frames evenly spread across the assessment interval:
        ``frame_ids[0]`` (start), ``frame_ids[-1]`` (end), and two
        uniformly-spaced midpoints. We scan the URL's parent directory
        for files whose extracted frame-ID falls in the range, sort, and
        uniform-subsample to 4. Falls back to [URL] if directory scan
        yields no files in range.
    """
    if not url:
        return []
    url_path = Path(url)
    start_path = data_root / url_path
    if not start_path.is_file():
        return []

    # Non-assessment: 1 frame (URL anchor)
    if task not in _INTERVAL_LEVEL_TASKS:
        return [str(start_path)]

    # Assessment: 4 frames (start + end + 2 midpoints from disk).
    if not frame_ids or len(frame_ids) == 1:
        return [str(start_path)]
    try:
        start_id = int(frame_ids[0])
        end_id = int(frame_ids[-1])
    except (TypeError, ValueError):
        return [str(start_path)]
    if end_id < start_id:
        end_id = start_id

    parent_abs = data_root / url_path.parent
    in_range = sorted(
        (fid, name)
        for (fid, name) in _list_frame_dir(parent_abs)
        if start_id <= fid <= end_id
    )
    if not in_range:
        return [str(start_path)]
    sampled = _uniform_pick(in_range, 4)
    return [str(parent_abs / name) for (_, name) in sampled]


def iter_case_record_chunks(
    jsonl_path: Path,
    *,
    data_root: Path,
) -> Iterator[LegacyChunk]:
    """Yield resolved chunks from one case_record JSONL.

    ``data_root`` should point at the canonical ``data/`` tree (e.g.
    ``/anvme/workspace/b306dd11-surggym/SurgAgentGym/data``) -- the
    same root the rest of SurgAgentGym uses for dataset frames.

    Per the source-data contract, each row provides exactly ONE
    representative frame URL (``url``). The emitted
    ``LegacyChunk.image_paths`` are then resolved as follows:

    - frame-level tasks: a single resolved path for ``url``
    - interval-level tasks: all on-disk frames in the inclusive
      ``[start_id, end_id]`` span from the same parent directory
    - unresolved/missing ``url``: no paths, so the chunk is dropped

    The interval metadata is also retained in
    ``extras["clip_duration_s"]`` / ``extras["n_source_frames"]`` for
    traceability.
    """
    n_total = 0
    n_kept = 0
    n_url_missing = 0
    n_empty_text = 0
    n_outlier_duration = 0
    n_multi_frame = 0
    for row in _read_jsonl(jsonl_path):
        n_total += 1
        text = str(row.get("transcript") or "").strip()
        if not text:
            n_empty_text += 1
            continue
        # NOTE: the _MAX_CHUNK_DURATION_S filter applies only to
        # tutorial_video (caption-segmentation defects). case_record
        # chunks legitimately span multi-minute phases (phase_recognition)
        # and entire procedures (skill_assessment / cvs_assessment), so
        # we do NOT filter by duration here.
        start_sec = _safe_float(row.get("start_sec"))
        end_sec = _safe_float(row.get("end_sec"))
        url = str(row.get("url") or "")
        task = (str(row["task"]).strip() if row.get("task") else None)
        frame_ids = list(row.get("frame_ids") or [])
        image_paths = _resolve_case_image_paths(url, frame_ids, task, data_root)
        if not image_paths:
            n_url_missing += 1
            continue
        if len(image_paths) >= 2:
            n_multi_frame += 1
        dataset = str(row.get("dataset") or "").strip() or "unknown"
        # video_id from url's parent dir name (collides for autolaparo where
        # all videos share `imgs/` -- content_hash below disambiguates)
        video_id = Path(url).parent.name or "novid"
        # Content hash includes task + transcript so multi-task chunks on
        # the same clip (cholect50 has tool_detection AND triplet_detection
        # rows for every (url, start_sec)) don't collide.
        content_hash = hashlib.sha1(
            f"{url}|{start_sec}|{task or ''}|{text}".encode("utf-8")
        ).hexdigest()[:10]
        item_id = (
            f"{CASE_RECORD_SOURCE_ID}__{dataset}__{video_id}__"
            f"{int(start_sec * 1000):08d}__{content_hash}"
        )
        yield LegacyChunk(
            item_id=item_id,
            source_id=CASE_RECORD_SOURCE_ID,
            source_type="case_record",
            text=text,
            image_paths=image_paths,  # 1 (frame-level) or N (interval-level)
            procedure=_coerce_str_list(row.get("procedure")),
            phase=_coerce_str_list(row.get("phase")),
            dataset=dataset,
            task=task,
            start_sec=start_sec,
            end_sec=end_sec,
            quality=_safe_float(row.get("quality"), default=1.0),
            extras={
                "video_id": video_id,
                "clip_duration_s": round(end_sec - start_sec, 3),
                "n_source_frames": len(frame_ids),
            },
        )
        n_kept += 1
    logger.info(
        "case_record %s: total=%d kept=%d skip_empty=%d skip_url_missing=%d "
        "skip_outlier_duration=%d multi_frame=%d",
        jsonl_path.name, n_total, n_kept, n_empty_text, n_url_missing,
        n_outlier_duration, n_multi_frame,
    )


# ---------------------------------------------------------------------------
# tutorial_video: ``frame_ids`` are already repo-root-relative paths.
# ---------------------------------------------------------------------------


def _resolve_tutorial_frames(
    frame_ids: list[Any],
    repo_root: Path,
) -> list[str]:
    """Resolve all tutorial_video frame paths. Subsampling deferred to
    retrieve time (qdrant_kb.retrieve takes video_frames=N).
    """
    resolved: list[str] = []
    for fid in frame_ids or []:
        s = str(fid).strip()
        if not s:
            continue
        candidate = (Path(s) if Path(s).is_absolute() else repo_root / s).resolve()
        if candidate.is_file():
            resolved.append(str(candidate))
    return resolved


def iter_tutorial_video_chunks(
    jsonl_path: Path,
    *,
    repo_root: Path,
) -> Iterator[LegacyChunk]:
    """Yield resolved chunks from the tutorial_video JSONL (surglavi).

    ``repo_root`` is the root that ``frame_ids`` are relative to -- in
    practice the b306dd11 shared workspace
    (``/anvme/workspace/b306dd11-surggym/SurgAgentGym``), which contains
    ``raw_data/knowledge_base/surglavi/frames/...``.
    """
    n_total = 0
    n_kept = 0
    n_no_frames = 0
    n_empty_text = 0
    n_outlier_duration = 0
    for row in _read_jsonl(jsonl_path):
        n_total += 1
        text = str(row.get("transcript") or "").strip()
        if not text:
            n_empty_text += 1
            continue
        start_sec = _safe_float(row.get("start_sec"))
        end_sec = _safe_float(row.get("end_sec"))
        if (end_sec - start_sec) > _MAX_CHUNK_DURATION_S:
            n_outlier_duration += 1
            continue
        frames = _resolve_tutorial_frames(
            frame_ids=row.get("frame_ids") or [],
            repo_root=repo_root,
        )
        if not frames:
            n_no_frames += 1
            continue
        url = str(row.get("url") or "")
        # video_id from URL: e.g. ".../936aWgzZu-8.Hamamsy_..." → "936aWgzZu-8"
        url_stem = Path(url).stem.split(".")[0]
        video_id = url_stem[:32] if url_stem else "novid"
        url_hash = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
        item_id = (
            f"{TUTORIAL_VIDEO_SOURCE_ID}__{video_id}__"
            f"{int(start_sec * 1000):08d}__{url_hash}"
        )
        yield LegacyChunk(
            item_id=item_id,
            source_id=TUTORIAL_VIDEO_SOURCE_ID,
            source_type="tutorial_video",
            text=text,
            image_paths=frames,
            procedure=_coerce_str_list(row.get("procedure")),
            phase=_coerce_str_list(row.get("phase")),
            dataset=str(row.get("source") or "surglavi"),
            task=None,
            start_sec=start_sec,
            end_sec=_safe_float(row.get("end_sec")),
            quality=_safe_float(row.get("quality"), default=1.0),
            extras={"video_id": video_id, "source_url": str(row.get("url") or "")},
        )
        n_kept += 1
    logger.info(
        "tutorial_video %s: total=%d kept=%d skip_empty=%d skip_no_frames=%d "
        "skip_outlier_duration=%d",
        jsonl_path.name, n_total, n_kept, n_empty_text, n_no_frames,
        n_outlier_duration,
    )


# ---------------------------------------------------------------------------
# Chunk → Abdullah-shape item dict
# ---------------------------------------------------------------------------


def chunk_to_item(chunk: LegacyChunk) -> dict[str, Any]:
    """Convert a LegacyChunk to the dict shape ``index.build_index`` expects.

    Field set mirrors ``staged_pipeline._case_elements_to_chunk_items`` so
    ``_to_payload`` and ``purge_record`` pick everything up correctly.
    """
    section_path = [chunk.source_type, chunk.dataset]
    breadcrumb = list(section_path)
    is_case = chunk.source_type == "case_record"

    return {
        "item_id": chunk.item_id,
        "entry_id": f"{chunk.source_id}__{chunk.dataset}",
        "source_id": chunk.source_id,
        "source_type": chunk.source_type,
        "document_type": "video_clip",
        "doc_type": "case" if is_case else "tutorial",
        "knowledge_type": None,  # let purge.infer_knowledge_type populate
        "procedure": chunk.procedure,
        "phase": chunk.phase,
        "tier": 1,
        "title": f"{chunk.source_type} clip ({chunk.dataset})",
        "year": None,
        "page_num": 1,
        "total_pages": 1,
        "section_heading": chunk.dataset,
        "section_path": section_path,
        "section_level": len(section_path),
        "breadcrumb": breadcrumb,
        "element_type": "case" if is_case else "video_segment",
        "caption": None,
        "image_path": chunk.image_paths[0],  # singular for Abdullah parity
        "image_paths": list(chunk.image_paths),  # plural list (new field)
        "image_embedding_ready": False,
        "table_markdown": None,
        "table_caption": None,
        "table_extraction_status": None,
        "table_extraction_confidence": None,
        "granularity": "case" if is_case else "segment",
        "chunk_type": "case_clip" if is_case else "tutorial_segment",
        "parent_id": None,
        "text": chunk.text,
        "video_id": chunk.extras.get("video_id"),
        "task": chunk.task,
        "dataset": chunk.dataset,
        "start_sec": chunk.start_sec,
        "end_sec": chunk.end_sec,
        "quality": chunk.quality,
    }
