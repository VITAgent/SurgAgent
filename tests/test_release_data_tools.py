"""Regression tests for the release data tools (hard-set materializer, preprocessing writes)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def _record(rid: str, task: str) -> dict:
    return {"id": rid, "answer": "a", "media": [], "metadata": {"dataset": "heichole", "task": task, "split": "test"}}


def test_build_hard_from_ids_orders_and_relabels_skill_segments(tmp_path):
    data = tmp_path / "data"
    _write_jsonl(data / "heichole/test/skill_assessment.jsonl", [_record("s1", "skill_assessment")])
    _write_jsonl(data / "heichole/test/calot_skill_assessment.jsonl", [_record("c1", "calot_skill_assessment")])
    _write_jsonl(data / "heichole/test/dissection_skill_assessment.jsonl", [_record("d1", "dissection_skill_assessment")])
    ids = tmp_path / "ids.jsonl"
    _write_jsonl(ids, [{"id": i, "dataset": "heichole", "task": "skill_assessment"} for i in ("d1", "s1", "c1")])

    subprocess.run(
        [sys.executable, str(ROOT / "scripts/build_hard_from_ids.py"), "--data-path", str(data), "--ids", str(ids)],
        check=True, capture_output=True,
    )

    out = [json.loads(line) for line in (data / "heichole/test/skill_assessment_hard.jsonl").read_text().splitlines()]
    assert [r["id"] for r in out] == ["d1", "s1", "c1"]
    assert {r["metadata"]["task"] for r in out} == {"skill_assessment"}


def test_build_hard_from_ids_refuses_to_write_through_symlink(tmp_path):
    data = tmp_path / "data"
    _write_jsonl(data / "heichole/test/action_recognition.jsonl", [_record("a1", "action_recognition")])
    target = tmp_path / "elsewhere.jsonl"
    target.write_text("keep\n")
    (data / "heichole/test/action_recognition_hard.jsonl").symlink_to(target)
    ids = tmp_path / "ids.jsonl"
    _write_jsonl(ids, [{"id": "a1", "dataset": "heichole", "task": "action_recognition"}])

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/build_hard_from_ids.py"), "--data-path", str(data), "--ids", str(ids)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert target.read_text() == "keep\n"


def test_released_hard_id_list_matches_manifest_counts():
    ids = [json.loads(line) for line in (ROOT / "data/splits/surgknowbench_hard_ids.jsonl").read_text().splitlines()]
    assert len(ids) == len({r["id"] for r in ids}) == 952
    manifest = [json.loads(line) for line in (ROOT / "data/manifests/paper-hard.jsonl").read_text().splitlines()]
    per_file = {m["path"]: m["records"] for m in manifest}
    counted: dict[str, int] = {}
    for r in ids:
        key = f"{r['dataset']}/test/{r['task']}_hard.jsonl"
        counted[key] = counted.get(key, 0) + 1
    assert counted == per_file


def test_preprocessing_keeps_tracked_templates(tmp_path):
    helper = _load(ROOT / "scripts/preprocess/_keep_existing.py", "_keep_existing")
    path = tmp_path / "templates" / "task.txt"
    helper.write_unless_exists(path, "built-in\n")
    assert path.read_text() == "built-in\n"
    path.write_text("paper version\n")
    helper.write_unless_exists(path, "built-in\n")
    assert path.read_text() == "paper version\n"
