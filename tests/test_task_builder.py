"""Tests for benchmarks.task_builder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.task_builder import (  # noqa: E402
    CHOLECT50,
    copy_split_jsonls_to_pilot_folder,
    merge_cholect50_val_to_pilot_jsonl,
    merge_pilot_folder_to_jsonl,
    normalize_dataset,
    strip_standard_splits,
)


def test_normalize_dataset_aliases() -> None:
    assert normalize_dataset("CholecT50") == CHOLECT50
    assert normalize_dataset("cholect50") == CHOLECT50
    assert normalize_dataset("HeiChole") == "heichole"
    assert normalize_dataset("cholec80-CVS") == "cholec80-cvs"


def test_normalize_dataset_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown dataset"):
        normalize_dataset("not-a-dataset")


def test_copy_split_jsonls_to_pilot_folder(tmp_path: Path) -> None:
    val = tmp_path / "cholect50" / "val"
    val.mkdir(parents=True)
    (val / "z.jsonl").write_text(json.dumps({"id": "z"}) + "\n", encoding="utf-8")
    (val / "a.jsonl").write_text(json.dumps({"id": "a"}) + "\n", encoding="utf-8")
    pilot, names = copy_split_jsonls_to_pilot_folder(tmp_path, "cholect50", "val")
    assert pilot == tmp_path / "cholect50" / "pilot"
    assert names == ["a.jsonl", "z.jsonl"]
    assert (pilot / "a.jsonl").read_text(encoding="utf-8").strip() == json.dumps({"id": "a"})


def test_copy_split_jsonls_to_pilot_folder_capped(tmp_path: Path) -> None:
    val = tmp_path / "cholect50" / "val"
    val.mkdir(parents=True)
    lines = "\n".join(json.dumps({"id": i}) for i in range(5)) + "\n"
    (val / "t.jsonl").write_text(lines, encoding="utf-8")
    pilot, _names = copy_split_jsonls_to_pilot_folder(
        tmp_path, "cholect50", "val", max_lines_per_file=2
    )
    out_lines = (pilot / "t.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(out_lines) == 2
    assert json.loads(out_lines[0])["id"] == 0
    assert json.loads(out_lines[1])["id"] == 1


def test_copy_split_uses_source_split_dir(tmp_path: Path) -> None:
    ext = tmp_path / "staging" / "val"
    ext.mkdir(parents=True)
    (ext / "t.jsonl").write_text(json.dumps({"id": 1}) + "\n", encoding="utf-8")
    (tmp_path / "cholect50").mkdir()
    pilot, _ = copy_split_jsonls_to_pilot_folder(
        tmp_path,
        "cholect50",
        "val",
        source_split_dir=ext,
    )
    assert (pilot / "t.jsonl").read_text(encoding="utf-8").strip() == json.dumps({"id": 1})


def test_strip_standard_splits(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    (ds / "train").mkdir(parents=True)
    (ds / "pilot").mkdir(parents=True)
    strip_standard_splits(ds)
    assert not (ds / "train").exists()
    assert (ds / "pilot").exists()


def test_merge_pilot_folder_to_jsonl(tmp_path: Path) -> None:
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    (pilot / "b.jsonl").write_text(json.dumps({"id": "2"}) + "\n", encoding="utf-8")
    (pilot / "a.jsonl").write_text(json.dumps({"id": "1"}) + "\n", encoding="utf-8")
    out = tmp_path / "all.jsonl"
    path, n = merge_pilot_folder_to_jsonl(pilot, out)
    assert n == 2
    assert path == out


def test_merge_cholect50_val_to_pilot_jsonl(tmp_path: Path) -> None:
    val = tmp_path / "cholect50" / "val"
    val.mkdir(parents=True)
    (val / "a.jsonl").write_text(
        json.dumps({"id": "1", "answer": "x"}) + "\n" + json.dumps({"id": "2"}) + "\n",
        encoding="utf-8",
    )
    (val / "b.jsonl").write_text(json.dumps({"id": "3"}) + "\n", encoding="utf-8")
    out = tmp_path / "tasks" / "pilot.jsonl"
    path, n = merge_cholect50_val_to_pilot_jsonl(tmp_path, out)
    assert path == out
    assert n == 3
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
