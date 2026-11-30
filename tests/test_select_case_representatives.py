"""One representative case record per (procedure, dataset, task, label set)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.knowledge_base import select_case_representatives as sel


def _row(**overrides) -> dict:
    row = {
        "url": "cholect50/videos/VID01/000001.png",
        "start_sec": 0.0,
        "end_sec": 1.0,
        "transcript": "t",
        "frame_ids": ["1"],
        "procedure": "cholecystectomy",
        "dataset": "cholect50",
        "task": "tool_detection",
        "video_id": "VID01",
        "split": "train",
        "labels": ["grasper"],
    }
    row.update(overrides)
    return row


def test_one_chunk_per_label_set_with_the_most_frames():
    rows = [
        _row(labels=["grasper", "hook"], frame_ids=["1", "2"], video_id="VID01"),
        _row(labels=["hook", "grasper"], frame_ids=["5", "6", "7"], video_id="VID02"),
        _row(labels=["grasper"], frame_ids=["9"], video_id="VID03"),
    ]

    selected = sel.select_representatives(rows)

    assert len(selected) == 2  # {grasper, hook} and {grasper}
    pair = next(r for r in selected if set(r["labels"]) == {"grasper", "hook"})
    assert pair["video_id"] == "VID02"  # most frame_ids wins


def test_ties_break_on_video_id_then_start_time():
    rows = [
        _row(video_id="VID05", start_sec=1.0),
        _row(video_id="VID02", start_sec=9.0),
        _row(video_id="VID02", start_sec=3.0),
    ]

    [selected] = sel.select_representatives(rows)

    assert (selected["video_id"], selected["start_sec"]) == ("VID02", 3.0)


def test_cells_are_separated_by_procedure_dataset_and_task():
    rows = [
        _row(),
        _row(task="triplet_detection"),
        _row(dataset="pitvis", procedure="pituitary surgery"),
    ]

    assert len(sel.select_representatives(rows)) == 3


def test_score_dicts_compare_as_label_sets():
    rows = [
        _row(task="cvs_assessment", labels={"c1": 2, "c2": 1, "c3": 0}, frame_ids=["1"]),
        _row(task="cvs_assessment", labels={"c3": 0, "c1": 2, "c2": 1}, frame_ids=["1", "2"]),
        _row(task="cvs_assessment", labels={"c1": 2, "c2": 2, "c3": 0}),
    ]

    assert len(sel.select_representatives(rows)) == 2


def test_rows_without_labels_are_rejected():
    row = _row()
    del row["labels"]
    with pytest.raises(ValueError, match="labels"):
        sel.select_representatives([row])


def test_run_writes_one_file_per_dataset_and_stats(tmp_path: Path):
    in_dir, out_dir = tmp_path / "case_record", tmp_path / "case_record_curated"
    in_dir.mkdir()
    rows = [_row(), _row(video_id="VID09"), _row(labels=["hook"])]
    (in_dir / "cholect50_chunks.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )

    stats = sel.run(in_dir, out_dir)

    written = [json.loads(line) for line in (out_dir / "cholect50_chunks.jsonl").read_text().splitlines()]
    assert len(written) == 2
    assert stats["total_input"] == 3 and stats["total_selected"] == 2
    assert json.loads((out_dir / "selection_stats.json").read_text())["total_selected"] == 2


def test_ingest_reads_the_curated_case_records(tmp_path: Path):
    import scripts.ingest_legacy_kb as ingest

    selector_output = sel.build_parser().parse_args([]).output_dir
    assert Path(selector_output).name == ingest.CASE_RECORD_SUBDIR

    curated = tmp_path / "chunks" / ingest.CASE_RECORD_SUBDIR
    curated.mkdir(parents=True)
    frame = tmp_path / "data" / "cholect50" / "videos" / "VID01" / "000001.png"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"png")
    (curated / "cholect50_chunks.jsonl").write_text(json.dumps(_row()) + "\n", encoding="utf-8")
    (tmp_path / "chunks" / "case_record").mkdir()  # raw label-runs are not ingested

    items = ingest._load_case_items(tmp_path / "chunks", tmp_path / "data", limit=None)

    assert [item["dataset"] for item in items] == ["cholect50"]
