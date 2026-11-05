import json
from pathlib import Path

from surgagent.datasets.dataloader import load_tasks_from_jsonl


def test_load_tasks_from_jsonl_supports_explicit_jsonl_path(tmp_path: Path):
    data_root = tmp_path / "data"
    dataset_dir = data_root / "demo"
    (dataset_dir / "templates").mkdir(parents=True)
    split_dir = dataset_dir / "test"
    split_dir.mkdir(parents=True)

    (dataset_dir / "templates" / "phase_recognition.txt").write_text("Question", encoding="utf-8")
    rows = [
        {"id": "a0", "answer": "A", "media": [], "metadata": {"task": "phase_recognition"}},
        {"id": "a1", "answer": "A", "media": [], "metadata": {"task": "phase_recognition"}},
        {"id": "a2", "answer": "A", "media": [], "metadata": {"task": "phase_recognition"}},
        {"id": "b0", "answer": "B", "media": [], "metadata": {"task": "phase_recognition"}},
        {"id": "b1", "answer": "B", "media": [], "metadata": {"task": "phase_recognition"}},
        {"id": "b2", "answer": "B", "media": [], "metadata": {"task": "phase_recognition"}},
    ]
    with (split_dir / "phase_recognition.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    tasks = load_tasks_from_jsonl(
        data_root=data_root,
        dataset="demo",
        task="phase_recognition",
        split="test",
        jsonl_path=split_dir / "phase_recognition.jsonl",
    )

    answers = [task.answer for task in tasks]
    assert len(tasks) == 6
    assert answers.count("A") == 3
    assert answers.count("B") == 3


def test_load_tasks_from_jsonl_respects_max_tasks_with_explicit_jsonl_path(tmp_path: Path):
    data_root = tmp_path / "data"
    dataset_dir = data_root / "demo"
    (dataset_dir / "templates").mkdir(parents=True)
    split_dir = dataset_dir / "test"
    split_dir.mkdir(parents=True)

    (dataset_dir / "templates" / "phase_recognition.txt").write_text("Question", encoding="utf-8")
    rows = [
        {"id": f"sample-{idx}", "answer": str(idx), "media": [], "metadata": {"task": "phase_recognition"}}
        for idx in range(6)
    ]
    jsonl_path = split_dir / "phase_recognition.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    tasks = load_tasks_from_jsonl(
        data_root=data_root,
        dataset="demo",
        task="phase_recognition",
        split="test",
        max_tasks=2,
        jsonl_path=jsonl_path,
    )

    assert [task.id for task in tasks] == ["sample-0", "sample-1"]
