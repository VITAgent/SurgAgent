"""Case-record and tutorial chunks keep the provenance the paper describes.

App. D.3.2/D.3.3: a case-record unit stores its text statement, image
reference, timestamps, frame IDs, dataset, task, split and annotation labels;
a tutorial chunk stores its transcript, procedure, time span and frame_ids.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.knowledge_base import build_dataset_chunks
from surgagent.knowledge_base.ingest.index import _to_payload
from surgagent.knowledge_base.ingest.legacy_chunks import (
    chunk_to_item,
    iter_case_record_chunks,
    iter_tutorial_video_chunks,
)


def _frame_row(frame_id: int, answer: list[str]) -> dict:
    return {
        "answer": answer,
        "metadata": {
            "video_id": "VID01",
            "frame_id": frame_id,
            "surgery_type": "laparoscopic cholecystectomy",
        },
        "media": [
            {
                "role": "primary",
                "path": f"cholect50/videos/VID01/{frame_id:06d}.png",
                "timestamp_sec": float(frame_id),
            }
        ],
    }


def test_case_builder_records_split_labels_and_video() -> None:
    rows = [_frame_row(1, ["grasper", "hook"]), _frame_row(2, ["hook", "grasper"])]
    describe, quality, _ = build_dataset_chunks._TASK_CONFIG["tool_detection"]

    records, _ = build_dataset_chunks.process_task(
        rows, "tool_detection", "cholect50", False, quality, describe, None
    )

    assert len(records) == 1  # same label set -> one label-run
    record = records[0]
    assert record["split"] == "train"
    assert record["labels"] == ["grasper", "hook"]
    assert record["video_id"] == "VID01"
    assert record["frame_ids"] == ["1", "2"]


def test_case_record_item_and_payload_keep_provenance(tmp_path: Path) -> None:
    frame = tmp_path / "data" / "cholect50" / "videos" / "VID01" / "000001.png"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"png")
    chunk_file = tmp_path / "cholect50_chunks.jsonl"
    chunk_file.write_text(
        json.dumps(
            {
                "url": "cholect50/videos/VID01/000001.png",
                "start_sec": 1.0,
                "end_sec": 2.0,
                "transcript": "During cholecystectomy, the following surgical instruments are visible: grasper, hook.",
                "frame_ids": ["1", "2"],
                "procedure": "cholecystectomy",
                "phase": [],
                "dataset": "cholect50",
                "task": "tool_detection",
                "video_id": "VID01",
                "split": "train",
                "labels": ["grasper", "hook"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    [chunk] = list(iter_case_record_chunks(chunk_file, data_root=tmp_path / "data"))
    payload = _to_payload(chunk_to_item(chunk))

    assert payload["split"] == "train"
    assert payload["labels"] == ["grasper", "hook"]
    assert payload["frame_ids"] == ["1", "2"]
    assert payload["video_id"] == "VID01"
    assert payload["dataset"] == "cholect50"
    assert payload["task"] == "tool_detection"
    assert payload["image_paths"] == [str(frame)]


def test_tutorial_item_and_payload_keep_frame_ids(tmp_path: Path) -> None:
    frames = ["raw_data/knowledge_base/surglavi/frames/vid/1.000.jpg",
              "raw_data/knowledge_base/surglavi/frames/vid/2.000.jpg"]
    for rel in frames:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"jpg")
    chunk_file = tmp_path / "surglavi_chunks.jsonl"
    chunk_file.write_text(
        json.dumps(
            {
                "url": "raw_data/knowledge_base/surglavi/videos/vid.mp4",
                "start_sec": 1.0,
                "end_sec": 2.5,
                "transcript": "The surgeon retracts the gallbladder fundus.",
                "frame_ids": frames,
                "procedure": "cholecystectomy",
                "source": "surglavi",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    [chunk] = list(iter_tutorial_video_chunks(chunk_file, repo_root=tmp_path))
    payload = _to_payload(chunk_to_item(chunk))

    assert payload["frame_ids"] == frames
    assert payload["procedure"] == ["cholecystectomy"]
    assert (payload["start_sec"], payload["end_sec"]) == (1.0, 2.5)
