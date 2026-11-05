from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.knowledge_base import build_dataset_chunks
from scripts.knowledge_base import build_surglavi_chunks
from scripts.knowledge_base import build_tutorial_manifests
from scripts.knowledge_base import embed_chunks


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_surglavi_builder_is_local_only_by_default(tmp_path: Path):
    data_dir = tmp_path / "SurgLaVi" / "data"
    videos_dir = tmp_path / "raw" / "surglavi" / "videos"
    output_dir = tmp_path / "chunks" / "tutorial_video"
    lists_dir = tmp_path / "raw" / "surglavi"

    local_id = "abcdefghijk"
    remote_id = "lmnopqrstuv"
    local_video = videos_dir / "hernia" / f"{local_id}.Local_Case.mp4"
    local_video.parent.mkdir(parents=True)
    local_video.write_bytes(b"video")

    _write_csv(
        data_dir / "ide_exports" / "videos.csv",
        [
            {
                "video_id": "1",
                "name": "local_hash",
                "url": f"https://www.youtube.com/watch?v={local_id}",
                "procedure_type": "hernia",
                "youtube_id": local_id,
            },
            {
                "video_id": "2",
                "name": "remote_hash",
                "url": f"https://www.youtube.com/watch?v={remote_id}",
                "procedure_type": "appendectomy",
                "youtube_id": remote_id,
            },
        ],
    )
    _write_csv(
        data_dir / "ide_exports" / "captions.csv",
        [
            {
                "caption_id": "1",
                "video_id": "1",
                "video_name": "local_hash",
                "level_id": "1",
                "start_time": "1.0",
                "end_time": "3.0",
                "is_surgical_content": "1",
                "is_descriptive": "1",
                "caption": "This local caption has enough useful surgical words",
            },
            {
                "caption_id": "2",
                "video_id": "2",
                "video_name": "remote_hash",
                "level_id": "1",
                "start_time": "4.0",
                "end_time": "7.0",
                "is_surgical_content": "1",
                "is_descriptive": "1",
                "caption": "This remote caption should be skipped by default",
            },
        ],
    )

    args = argparse.Namespace(
        surglavi_dir=str(data_dir),
        videos_dir=str(videos_dir),
        lists_dir=str(lists_dir),
        output_dir=str(output_dir),
        data_root=str(tmp_path),
        min_words=5,
        limit=None,
        include_remote_fallback=False,
        dry_run=False,
    )
    build_surglavi_chunks.run(args)

    rows = _read_jsonl(output_dir / "surglavi_chunks.jsonl")
    assert len(rows) == 1
    assert rows[0]["url"] == str(local_video.relative_to(tmp_path))
    assert not rows[0]["url"].startswith("http")

    stats = json.loads((output_dir / "surglavi_build_stats.json").read_text(encoding="utf-8"))
    assert stats["local_only"] is True
    assert stats["skipped_remote_url"] == 1


def test_tutorial_manifest_collects_only_referenced_frames(tmp_path: Path):
    frame_a = tmp_path / "raw_data" / "knowledge_base" / "surglavi" / "frames" / "vid" / "1.000.jpg"
    frame_b = tmp_path / "raw_data" / "knowledge_base" / "surglavi" / "frames" / "vid" / "2.000.jpg"
    unused = tmp_path / "raw_data" / "knowledge_base" / "surglavi" / "frames" / "vid" / "3.000.jpg"
    video = tmp_path / "raw_data" / "knowledge_base" / "surglavi" / "videos" / "proc" / "vid.mp4"
    for path in (frame_a, frame_b, unused, video):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    chunk_path = tmp_path / "chunks.jsonl"
    rows = [
        {
            "url": str(video.relative_to(tmp_path)),
            "frame_ids": [str(frame_a.relative_to(tmp_path)), str(frame_b.relative_to(tmp_path))],
        },
        {
            "url": str(video.relative_to(tmp_path)),
            "frame_ids": [str(frame_a.relative_to(tmp_path))],
        },
    ]
    chunk_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    refs = build_tutorial_manifests.collect_references([chunk_path], data_root=tmp_path)
    assert refs["remote_url_count"] == 0
    assert refs["empty_frame_rows"] == 0
    assert refs["frames"] == sorted(
        [str(frame_a.relative_to(tmp_path)), str(frame_b.relative_to(tmp_path))]
    )
    assert str(unused.relative_to(tmp_path)) not in refs["frames"]


def test_embed_defaults_are_canonical_surglavi_only():
    assert embed_chunks._TUTORIAL_INPUTS == [
        "raw_data/knowledge_base/chunks/tutorial_video/surglavi_chunks.jsonl"
    ]
    assert all("gensurgery" not in path for path in embed_chunks._TUTORIAL_INPUTS)
    assert all("/case_record/" in path for path in embed_chunks._CASE_INPUTS)

    tutorial_paths = embed_chunks._image_paths_for_row(
        {"frame_ids": ["raw_data/knowledge_base/surglavi/frames/a.jpg"]},
        "tutorial_video",
        Path("/repo"),
        3,
    )
    case_paths = embed_chunks._image_paths_for_row(
        {"url": "cholect50/videos/VID01/000000.png"},
        "case_record",
        Path("/repo/data"),
        3,
    )
    assert tutorial_paths == [Path("/repo/raw_data/knowledge_base/surglavi/frames/a.jpg")]
    assert case_paths == [Path("/repo/data/cholect50/videos/VID01/000000.png")]


def test_case_builder_default_output_is_canonical_case_record():
    parser = build_dataset_chunks.build_parser()
    args = parser.parse_args([])
    assert args.output_dir.endswith("raw_data/knowledge_base/chunks/case_record")
