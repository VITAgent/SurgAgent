"""Tests for the benchmark base class and SurgKnowBench."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import envs  # noqa: F401

import pytest
from benchmarks.surgknow_bench import SurgKnowBench
from surgagent.benchmark.base import TaskInstance, BenchmarkConfig


class TestTaskInstance:
    def test_goal_accessor(self):
        t = TaskInstance(id="t0", data={"goal": "What is a trocar?", "answer": "instrument"})
        assert t.goal == "What is a trocar?"

    def test_answer_accessor(self):
        t = TaskInstance(id="t0", data={"question": "q", "ground_truth": "ans"})
        assert t.answer == "ans"

    def test_to_dict(self):
        t = TaskInstance(id="t0", data={"goal": "q"})
        d = t.to_dict()
        assert d["id"] == "t0"

    def test_to_payload(self):
        t = TaskInstance(
            id="t0",
            data={"goal": "q", "context": {"task": "tool_detection"}},
            metadata={"dataset": "cholec80"},
        )
        payload = t.to_payload()
        assert payload["id"] == "t0"
        assert payload["metadata"]["dataset"] == "cholec80"


def test_batch_runner_metadata_reads_taskinstance_dict_answer():
    from surgagent.core.schema import StepRecord, ValidationResult
    from surgagent.runners.batch import BatchRunner

    runner = object.__new__(BatchRunner)
    runner.agent = type("Agent", (), {"config": {"model": "unit-test-model"}})()

    task = TaskInstance(
        id="pitvis-phase_recognition-test-video01-000024",
        data={"answer": "nasal corridor creation"},
        metadata={"dataset": "pitvis", "task": "phase_recognition"},
    ).to_dict()
    step = StepRecord(
        step=0,
        action=None,
        observation={},
        direct_answer="sphenoid sinus clearance",
        reward=0.0,
        terminated=True,
        truncated=False,
        validation=ValidationResult(),
    )

    metadata = runner._build_episodic_metadata(task, [step])

    assert metadata["dataset"] == "pitvis"
    assert metadata["task"] == "phase_recognition"
    assert metadata["ground_truth"] == "nasal corridor creation"
    assert metadata["prediction"] == "sphenoid sinus clearance"


def test_batch_runner_record_from_dict_preserves_tool_failure_fields():
    from surgagent.runners.batch import BatchRunner

    payload = {
        "task_id": "t-0",
        "idx": 0,
        "reward": 0.0,
        "terminated": False,
        "truncated": False,
        "trajectory": [{
            "step": 0,
            "reward": 0.0,
            "terminated": False,
            "truncated": False,
            "tool_success": False,
            "tool_error": "Repeated retrieve call rejected.",
            "tool_metadata": {"retrieve_guardrail": {"blocked": True}},
        }],
        "chat": [],
        "metadata": {},
    }

    record = BatchRunner._record_from_dict(payload)

    assert record.steps[0].error == ""
    assert record.steps[0].tool_error == "Repeated retrieve call rejected."
    assert record.steps[0].tool_metadata == {"retrieve_guardrail": {"blocked": True}}


def test_batch_runner_parse_error_falls_back_to_complete_submit():
    from types import SimpleNamespace

    from surgagent.agents.base import AgentResponse
    from surgagent.runners.batch import BatchRunner

    class ParseFailAgent:
        config = {"model": "parse-fail-model"}
        total_usage = {}
        total_cost = {}

        def reset(self):
            pass

        def act(self, observation):
            return AgentResponse(
                raw_request=[{"role": "user", "content": "q"}],
                raw_response='{"reasoning": "oops"',
                error="JSON decode error: expected closing brace",
            )

    class SubmitEnv:
        max_steps = 3
        env_config = {
            "condition": "C1",
            "visual_config": "V1",
            "toolbox": {"tools": ["perceive"], "resolved_tools": ["perceive", "submit"]},
            "kb": {"enabled": False},
        }

        def __init__(self):
            self.chat = SimpleNamespace(full_messages=[])

        def reset(self, options=None):
            return {
                "goal": "Which phase?",
                "available_tools": [{"name": "submit", "parameters": []}],
            }, {}

        def step(self, action, **params):
            self.chat.full_messages.append({"role": "assistant", "content": action})
            return {}, 0.0, True, False, {
                "termination_task": "success",
                "tool_success": True,
                "tool_metadata": {"submitted_answer": params.get("answer", "")},
            }

    runner = BatchRunner(env=SubmitEnv(), agent=ParseFailAgent(), verbose=False)
    record = runner.run([{
        "id": "task-parse-fail",
        "answer": "preparation",
        "metadata": {"dataset": "unit", "task": "phase_recognition"},
    }])[0]

    assert record.terminated is True
    assert record.truncated is False
    assert record.metadata["termination_task"] == "parse_error"
    assert record.metadata["prediction"] == ""
    assert record.steps[0].action.action == "submit"
    assert record.steps[0].error == "JSON decode error: expected closing brace"
    assert record.steps[0].tool_metadata["fallback_action"] == "submit"


class TestSurgKnowBench:
    @pytest.fixture
    def benchmark(self):
        return SurgKnowBench()

    def test_load_test_tasks(self, benchmark):
        tasks = benchmark.load_tasks(split="test")
        assert len(tasks) > 0
        assert all(isinstance(t, TaskInstance) for t in tasks)

    def test_load_train_tasks(self, benchmark):
        tasks = benchmark.load_tasks(split="train")
        assert len(tasks) > 0

    def test_task_metadata(self, benchmark):
        tasks = benchmark.load_tasks(split="test")
        assert all("difficulty" in t.metadata for t in tasks)
        assert all("category" in t.metadata for t in tasks)

    def test_unknown_split_raises(self, benchmark):
        with pytest.raises(ValueError, match="Unknown split"):
            benchmark.load_tasks(split="validation_xyz")

    def test_make_env(self, benchmark):
        env = benchmark.make_env()
        assert env is not None
        env.close()

    def test_load_cholec80_tool_tasks(self):
        data_root = Path("data")
        if not (data_root / "tool_annotations").exists():
            pytest.skip("Cholec80 data not found (data/tool_annotations/)")
        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholec80",
            task_filter={"task": "tool_detection", "media_mode": "both"},
            max_tasks=3,
        ))
        tasks = benchmark.load_tasks(split="test")
        assert len(tasks) == 3
        assert all(t.context["dataset"] == "cholec80" for t in tasks)
        assert all(t.context["task"] == "tool_detection" for t in tasks)
        assert all(t.context["surgery_type"] == "laparoscopic cholecystectomy" for t in tasks)
        assert all(any(item["kind"] == "image" for item in t.media) for t in tasks)
        assert all(any(item["kind"] == "video" for item in t.media) for t in tasks)
        assert all(t.video_path.endswith(".mp4") for t in tasks)

    def test_load_cholec80_image_only_tasks_by_default(self):
        data_root = Path("data")
        if not (data_root / "tool_annotations").exists():
            pytest.skip("Cholec80 data not found (data/tool_annotations/)")
        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholec80",
            task_filter={"task": "tool_detection"},
            max_tasks=1,
        ))
        task = benchmark.load_tasks(split="test")[0]
        assert task.context["surgery_type"] == "laparoscopic cholecystectomy"
        assert [item["kind"] for item in task.media] == ["image"]

    def test_load_cholec80_video_only_tasks(self):
        data_root = Path("data")
        if not (data_root / "tool_annotations").exists():
            pytest.skip("Cholec80 data not found (data/tool_annotations/)")
        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholec80",
            task_filter={"task": "tool_detection", "media_mode": "video"},
            max_tasks=1,
        ))
        task = benchmark.load_tasks(split="test")[0]
        assert [item["kind"] for item in task.media] == ["video"]

    def test_load_cholec80_fallback_tool_detection_uses_label_lists(self, tmp_path):
        from surgagent.datasets.cholec80 import TOOL_LABELS, _load_tool_detection_tasks

        root = tmp_path / "cholec80"
        ann_dir = root / "tool_annotations"
        ann_dir.mkdir(parents=True, exist_ok=True)

        annotation_path = ann_dir / "video49-tool.txt"
        with annotation_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["Frame", *TOOL_LABELS], delimiter="\t")
            writer.writeheader()
            writer.writerow({"Frame": "0", **{label: "0" for label in TOOL_LABELS}})
            writer.writerow({
                "Frame": "25",
                **{label: ("1" if label in {"Grasper", "Hook"} else "0") for label in TOOL_LABELS},
            })

        tasks = _load_tool_detection_tasks(root=root, split="test", video_ids=[49], media_mode="image")

        assert len(tasks) == 2
        assert tasks[0].answer == []
        assert tasks[1].answer == ["Grasper", "Hook"]

    def test_load_cholect50_from_jsonl_tool_detection(self):
        """CholecT50 loaded from data JSONL; success = returned content is correct."""
        data_root = Path(__file__).resolve().parent.parent / "data"
        if not (data_root / "cholect50" / "val" / "tool_detection.jsonl").exists():
            pytest.skip("CholecT50 JSONL not found (data/cholect50/val/)")
        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholect50",
            task_filter={"task": "tool_detection"},
            max_tasks=3,
        ))
        tasks = benchmark.load_tasks(split="val")
        assert len(tasks) == 3
        for t in tasks:
            assert t.goal, "goal should be filled from template"
            assert t.answer is not None, "answer should have a value"
            assert t.metadata.get("dataset") == "cholect50"
            assert t.metadata.get("task") == "tool_detection"
            assert len(t.media) > 0, "media should have content"

    def test_load_cholect50_from_jsonl_phase_recognition(self):
        """CholecT50 phase_recognition loaded from JSONL."""
        data_root = Path(__file__).resolve().parent.parent / "data"
        if not (data_root / "cholect50" / "val" / "phase_recognition.jsonl").exists():
            pytest.skip("CholecT50 phase_recognition JSONL not found")
        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholect50",
            task_filter={"task": "phase_recognition"},
            max_tasks=2,
        ))
        tasks = benchmark.load_tasks(split="val")
        assert len(tasks) >= 1
        for t in tasks:
            assert t.goal
            assert t.metadata.get("task") == "phase_recognition"

    def test_load_cholect50_from_jsonl_triplet_detection(self):
        """CholecT50 triplet_detection loaded from JSONL."""
        data_root = Path(__file__).resolve().parent.parent / "data"
        if not (data_root / "cholect50" / "val" / "triplet_detection.jsonl").exists():
            pytest.skip("CholecT50 triplet_detection JSONL not found")
        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholect50",
            task_filter={"task": "triplet_detection"},
            max_tasks=2,
        ))
        tasks = benchmark.load_tasks(split="val")
        assert len(tasks) >= 1
        for t in tasks:
            assert t.goal
            assert t.metadata.get("task") == "triplet_detection"

    def test_load_cholec80_cvs_from_jsonl_train(self):
        """Cholec80-CVS cvs_assessment from unified JSONL (goal from template)."""
        data_root = Path(__file__).resolve().parent.parent / "data"
        jsonl = data_root / "cholec80-CVS" / "train" / "cvs_assessment.jsonl"
        if not jsonl.exists():
            pytest.skip("Cholec80-CVS train JSONL not found")
        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholec80-CVS",
            task_filter={"task": "cvs_assessment"},
            max_tasks=3,
        ))
        tasks = benchmark.load_tasks(split="train")
        assert len(tasks) >= 1
        allowed = {0, 1, 2}
        for t in tasks:
            assert t.goal, "goal should be filled from template"
            assert t.metadata.get("task") == "cvs_assessment"
            assert t.metadata.get("dataset") == "cholec80-CVS"
            assert isinstance(t.answer, dict)
            assert set(t.answer.keys()) == {"c1", "c2", "c3"}
            for k in ("c1", "c2", "c3"):
                v = t.answer[k]
                assert int(v) in allowed, f"expected int 0-2, got {v!r}"
            assert t.metadata.get("task_level") == "L3"
            t0 = int(t.metadata["interval_start_sec"])
            t1 = int(t.metadata["interval_end_sec"])
            if t1 < t0:
                t0, t1 = t1, t0
            assert len(t.media) == t1 - t0 + 1, "loader should expand JSONL endpoints to all 1 Hz frames"
            for item in t.media:
                p = Path(str(item.get("path", "")))
                assert "cholec80" in p.parts and "frames" in p.parts, (
                    "CVS JSONL media must resolve under shared data/cholec80/frames/ (not cholec80-CVS/frames)"
                )

    def test_load_cholec80_cvs_from_debug_jsonl_when_main_file_is_missing(self):
        """Fall back to ``task_debug.jsonl`` before the built-in SurgKnow samples."""
        data_root = Path(__file__).resolve().parent.parent / "data"
        main_jsonl = data_root / "cholec80-CVS" / "test" / "cvs_assessment.jsonl"
        debug_jsonl = data_root / "cholec80-CVS" / "test" / "cvs_assessment_debug.jsonl"
        if main_jsonl.exists() or not debug_jsonl.exists():
            pytest.skip("Requires only cholec80-CVS/test/cvs_assessment_debug.jsonl to exist.")
        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholec80-CVS",
            task_filter={"task": "cvs_assessment"},
            max_tasks=1,
        ))

        tasks = benchmark.load_tasks(split="test")

        assert len(tasks) == 1
        task = tasks[0]
        assert task.metadata.get("dataset") == "cholec80-CVS"
        assert task.metadata.get("task") == "cvs_assessment"
        assert str(task.id).startswith("cholec80-CVS-cvs_assessment-")
        assert len(task.media) >= 1

    def test_load_cholect50_from_jsonl_tool_localization(self):
        """CholecT50 tool_localization loaded from JSONL (aggregated: one task per frame, answer = list of bboxes)."""
        data_root = Path(__file__).resolve().parent.parent / "data"
        if not (data_root / "cholect50" / "val" / "tool_localization.jsonl").exists():
            pytest.skip("CholecT50 tool_localization JSONL not found")
        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholect50",
            task_filter={"task": "tool_localization"},
            max_tasks=2,
        ))
        tasks = benchmark.load_tasks(split="val")
        assert len(tasks) >= 1
        for t in tasks:
            assert t.goal
            assert t.metadata.get("task") == "tool_localization"
            ans = t.answer
            assert isinstance(ans, list), "answer should be list of bboxes"
            if ans:
                assert "instrument" in ans[0] and "x1" in ans[0]

    def test_load_cholect50_fallback_tool_localization_uses_box_list_with_instrument(self, tmp_path):
        from surgagent.datasets.cholect50 import load_cholect50_tasks

        root = tmp_path / "cholect50"
        labels_dir = root / "labels"
        frame_dir = root / "frames" / "VID92"
        labels_dir.mkdir(parents=True, exist_ok=True)
        frame_dir.mkdir(parents=True, exist_ok=True)

        frame_path = frame_dir / "frame_000057.jpg"
        frame_path.write_bytes(b"0" * 10_001)

        annotation = {
            "categories": {
                "instrument": {"1": "grasper"},
                "phase": {"0": "Preparation"},
                "triplet": {"0": "grasper,grasp,gallbladder"},
            },
            "annotations": {
                "57": [[0, 1, 0, 0.1, 0.2, 0.3, 0.4, 0, 0, 0, 0, 0, 0, 0, 0]],
            },
        }
        (labels_dir / "VID92.json").write_text(json.dumps(annotation), encoding="utf-8")

        tasks = load_cholect50_tasks(
            data_root=root,
            split="test",
            task="tool_localization",
            max_tasks=1,
            media_mode="image",
        )

        assert len(tasks) == 1
        assert tasks[0].answer == [{
            "instrument": "grasper",
            "x1": 0.1,
            "y1": 0.2,
            "w": 0.3,
            "h": 0.4,
        }]

    def test_evaluate_tool_detection_perfect_match(self, benchmark):
        """``evaluate`` returns nested structure (not top-level ``accuracy``)."""
        results = [
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "tool_detection",
                    "task_level": "L1",
                    "model": "demo-model",
                    "ground_truth": "grasper",
                    "prediction": "grasper",
                },
            },
        ]
        metrics = benchmark.evaluate(results)
        assert metrics["overall"]["total_tasks"] == 1
        assert metrics["overall"]["datasets"]["cholect50"]["by_task"]["tool_detection"] == 1
        cell = metrics["demo-model"]["datasets"]["cholect50"]["tasks"]["tool_detection"]
        assert cell["n"] == 1
        assert cell["metrics"]["f1"] == 1.0
        assert cell["metrics"]["accuracy"] == 1.0

    def test_evaluate_tool_detection_mismatch(self, benchmark):
        results = [
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "tool_detection",
                    "task_level": "L1",
                    "model": "demo-model",
                    "ground_truth": "grasper",
                    "prediction": "none",
                },
            },
        ]
        metrics = benchmark.evaluate(results)
        cell = metrics["demo-model"]["datasets"]["cholect50"]["tasks"]["tool_detection"]
        assert cell["metrics"]["f1"] == 0.0
        assert cell["metrics"]["accuracy"] == 0.0

    def test_evaluate_tool_detection_accepts_stringified_json_label_lists(self, benchmark):
        results = [
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "tool_detection",
                    "task_level": "L1",
                    "model": "demo-model",
                    "ground_truth": [],
                    "prediction": "[]",
                },
            },
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "tool_detection",
                    "task_level": "L1",
                    "model": "demo-model",
                    "ground_truth": ["grasper"],
                    "prediction": "[\"grasper\"]",
                },
            },
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "tool_detection",
                    "task_level": "L1",
                    "model": "demo-model",
                    "ground_truth": ["grasper", "hook"],
                    "prediction": "[\"grasper\", \"bipolar\"]",
                },
            },
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "tool_detection",
                    "task_level": "L1",
                    "model": "demo-model",
                    "ground_truth": ["hook"],
                    "prediction": "[\"grasper\"]",
                },
            },
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "tool_detection",
                    "task_level": "L1",
                    "model": "demo-model",
                    "ground_truth": ["clipper", "grasper"],
                    "prediction": "[\"grasper\"]",
                },
            },
        ]
        metrics = benchmark.evaluate(results)
        cell = metrics["demo-model"]["datasets"]["cholect50"]["tasks"]["tool_detection"]
        # tool_detection is in EMPTY_AS_LABEL_TASKS, so the empty-set row
        # (GT=[] vs pred="[]") contributes a TP for the synthetic <no_label>
        # class instead of being ignored as TN. Macro-F1 averages over the
        # GT-positive label space {grasper, hook, clipper} augmented by
        # <no_label>; micro precision/recall/F1 also pick up the <no_label> TP.
        assert cell["metrics"]["accuracy"] == 0.4
        assert cell["metrics"]["precision"] == 0.6667
        assert cell["metrics"]["recall"] == 0.5714
        assert cell["metrics"]["f1"] == 0.6154
        assert cell["metrics"]["macro_f1"] == 0.4643
        assert cell["metrics"]["jaccard"] == 0.4444

    def test_evaluate_triplet_detection_reports_triplet_and_component_metrics(self, benchmark):
        results = [
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "triplet_detection",
                    "task_level": "L2",
                    "model": "demo-model",
                    "ground_truth": [
                        {"instrument": "grasper", "verb": "grasp", "target": "gallbladder"},
                    ],
                    "prediction": '[{"instrument": "grasper", "verb": "grasp", "target": "gallbladder"}]',
                },
            },
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "triplet_detection",
                    "task_level": "L2",
                    "model": "demo-model",
                    "ground_truth": [
                        {"instrument": "hook", "verb": "dissect", "target": "tissue"},
                    ],
                    "prediction": '[{"instrument": "hook", "verb": "grasp", "target": "tissue"}]',
                },
            },
        ]
        metrics = benchmark.evaluate(results)
        cell = metrics["demo-model"]["datasets"]["cholect50"]["tasks"]["triplet_detection"]

        assert cell["metrics"]["accuracy"] == 0.5
        assert cell["metrics"]["precision"] == 0.5
        assert cell["metrics"]["recall"] == 0.5
        assert cell["metrics"]["f1"] == 0.5
        assert cell["metrics"]["macro_f1"] == 0.5
        assert cell["metrics"]["jaccard"] == 0.3333

        assert cell["metrics"]["instrument_accuracy"] == 1.0
        assert cell["metrics"]["instrument_precision"] == 1.0
        assert cell["metrics"]["instrument_recall"] == 1.0
        assert cell["metrics"]["instrument_f1"] == 1.0
        assert cell["metrics"]["instrument_macro_f1"] == 1.0
        assert cell["metrics"]["instrument_jaccard"] == 1.0

        assert cell["metrics"]["verb_accuracy"] == 0.5
        assert cell["metrics"]["verb_precision"] == 0.5
        assert cell["metrics"]["verb_recall"] == 0.5
        assert cell["metrics"]["verb_f1"] == 0.5
        assert cell["metrics"]["verb_macro_f1"] == 0.3333
        assert cell["metrics"]["verb_jaccard"] == 0.3333

        assert cell["metrics"]["target_accuracy"] == 1.0
        assert cell["metrics"]["target_precision"] == 1.0
        assert cell["metrics"]["target_recall"] == 1.0
        assert cell["metrics"]["target_f1"] == 1.0
        assert cell["metrics"]["target_macro_f1"] == 1.0
        assert cell["metrics"]["target_jaccard"] == 1.0

    def test_evaluate_empty(self, benchmark):
        metrics = benchmark.evaluate([])
        assert metrics == {}

    def test_evaluate_tool_detection_promotes_empty_to_no_label_class(self, benchmark):
        """Empty answers on tasks in EMPTY_AS_LABEL_TASKS contribute as a TP for
        the synthetic ``<no_label>`` class instead of being ignored as TN.

        Two frames, both with empty GT and empty pred — under the old (TN-only)
        convention this gave macro-F1 = 0 (no positive class predicted). Under
        the sentinel convention, ``<no_label>`` becomes a class with F1 = 1.
        """
        results = [
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "tool_detection",
                    "task_level": "L1",
                    "model": "demo-model",
                    "ground_truth": [],
                    "prediction": "[]",
                },
            },
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "tool_detection",
                    "task_level": "L1",
                    "model": "demo-model",
                    "ground_truth": [],
                    "prediction": "[]",
                },
            },
        ]
        metrics = benchmark.evaluate(results)
        cell = metrics["demo-model"]["datasets"]["cholect50"]["tasks"]["tool_detection"]
        assert cell["metrics"]["accuracy"] == 1.0
        assert cell["metrics"]["macro_f1"] == 1.0
        assert cell["metrics"]["f1"] == 1.0

    def test_evaluate_phase_recognition_does_not_apply_no_label_sentinel(self, benchmark):
        """Phase recognition is single-label (every frame has a phase), so
        sentinel must NOT fire there. An empty / whitespace prediction stays a
        miss and pulls macro-F1 down rather than rewarding a synthetic class."""
        results = [
            {
                "metadata": {
                    "dataset": "cholec80",
                    "task": "phase_recognition",
                    "task_level": "L2",
                    "model": "demo-model",
                    "ground_truth": "preparation",
                    "prediction": "",
                },
            },
            {
                "metadata": {
                    "dataset": "cholec80",
                    "task": "phase_recognition",
                    "task_level": "L2",
                    "model": "demo-model",
                    "ground_truth": "preparation",
                    "prediction": "preparation",
                },
            },
        ]
        metrics = benchmark.evaluate(results)
        cell = metrics["demo-model"]["datasets"]["cholec80"]["tasks"]["phase_recognition"]
        # 1 of 2 correct → accuracy 0.5; the empty pred is a genuine miss, not
        # a sentinel-class match. macro-F1 is computed only over GT classes
        # ({preparation}), not augmented with <no_label>.
        assert cell["metrics"]["accuracy"] == 0.5
        assert cell["metrics"]["macro_f1"] == 0.6667

    def test_evaluate_sidecar_json_shape(self, benchmark, tmp_path):
        """Document ``run_batch``-style outputs: return dict + ``<stem>_eval.json`` on disk.

        When you run::

            python scripts/run_batch.py ... --output results/foo.jsonl

        you get:

        1. **Episodic JSONL** (``results/foo.jsonl``) — one JSON object per line from
           :class:`~surgagent.core.schema.EpisodeRecord.to_dict` (trajectory, chat,
           ``metadata`` with ``ground_truth`` / ``prediction`` / ``agent_config`` / …).

        2. **Evaluation JSON** (``results/foo_eval.json``) — single file.  Top-level
           keys are ``episodic_jsonl``, ``overall``, one object per model name, and
           optional ``benchmark_config`` / ``agent_config`` / ``env_config`` (no
           enclosing ``"metrics"`` wrapper).  Task cells include ``accuracy``,
           ``precision``, ``recall``, ``f1`` for label-set tasks such as
           ``tool_detection``.

        This test builds minimal episode-shaped dicts (same ``metadata`` keys as JSONL
        rows) and checks the sidecar file content.
        """
        episodic = tmp_path / "batch_smoke.jsonl"
        episodic.parent.mkdir(parents=True, exist_ok=True)
        episodic.write_text("", encoding="utf-8")

        results = [
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "tool_detection",
                    "task_level": "L1",
                    "model": "Qwen/Qwen3-VL-8B-Instruct",
                    "ground_truth": "grasper, hook",
                    "prediction": "hook, grasper",
                },
            },
        ]
        metrics = benchmark.evaluate(results, episodic_jsonl=episodic)

        sidecar = episodic.with_name(f"{episodic.stem}_eval.json")
        assert sidecar.is_file()
        on_disk = json.loads(sidecar.read_text(encoding="utf-8"))

        assert set(on_disk.keys()) == {"episodic_jsonl", "overall", "Qwen/Qwen3-VL-8B-Instruct"}
        assert Path(on_disk["episodic_jsonl"]) == episodic
        assert on_disk["overall"] == metrics["overall"]
        assert on_disk["Qwen/Qwen3-VL-8B-Instruct"] == metrics["Qwen/Qwen3-VL-8B-Instruct"]
        assert metrics["overall"]["total_tasks"] == 1
        assert "Qwen/Qwen3-VL-8B-Instruct" in metrics
        tasks_block = metrics["Qwen/Qwen3-VL-8B-Instruct"]["datasets"]["cholect50"]["tasks"]
        assert "tool_detection" in tasks_block
        assert tasks_block["tool_detection"]["n"] == 1
        assert "f1" in tasks_block["tool_detection"]["metrics"]
        assert "accuracy" in tasks_block["tool_detection"]["metrics"]

        csv_sidecar = episodic.with_name(f"{episodic.stem}_eval.csv")
        assert csv_sidecar.is_file()
        with csv_sidecar.open(encoding="utf-8") as f:
            cr = list(csv.DictReader(f))
        assert len(cr) == 1
        assert cr[0]["model"] == "Qwen/Qwen3-VL-8B-Instruct"
        assert cr[0]["dataset"] == "cholect50"
        assert cr[0]["task"] == "tool_detection"
        assert cr[0]["task_level"] == "L1"
        assert cr[0]["n_episodes"] == "1"
        assert float(cr[0]["f1"]) == 1.0
        assert float(cr[0]["accuracy"]) == 1.0

    def test_evaluate_clears_single_task_filter_for_multi_task_aggregate(self, benchmark, tmp_path):
        episodic = tmp_path / "aggregate.jsonl"
        episodic.write_text("", encoding="utf-8")

        results = [
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "phase_recognition",
                    "task_level": "L2",
                    "model": "demo-model",
                    "ground_truth": "1",
                    "prediction": "1",
                },
            },
            {
                "metadata": {
                    "dataset": "cholect50",
                    "task": "tool_detection",
                    "task_level": "L1",
                    "model": "demo-model",
                    "ground_truth": "grasper",
                    "prediction": "grasper",
                },
            },
        ]

        benchmark.evaluate(
            results,
            episodic_jsonl=episodic,
            benchmark_config={
                "dataset": "cholect50",
                "task_filter": {"task": "tool_detection"},
            },
        )

        sidecar = episodic.with_name(f"{episodic.stem}_eval.json")
        on_disk = json.loads(sidecar.read_text(encoding="utf-8"))
        assert on_disk["benchmark_config"]["task_filter"]["task"] == "tool_detection"
        assert on_disk["benchmark_config"]["task_filter"]["tasks"] == [
            "phase_recognition",
            "tool_detection",
        ]

    def test_evaluate_uses_configured_dataset_name_in_sidecar(self, benchmark, tmp_path):
        episodic = tmp_path / "cataract.jsonl"
        episodic.write_text("", encoding="utf-8")

        results = [
            {
                "metadata": {
                    "dataset": "cataract101",
                    "task": "phase_recognition",
                    "task_level": "L2",
                    "model": "demo-model",
                    "ground_truth": "phase1",
                    "prediction": "phase1",
                },
            },
        ]

        benchmark.evaluate(
            results,
            episodic_jsonl=episodic,
            benchmark_config={
                "dataset": "cataract-101",
                "task_filter": {"task": "phase_recognition"},
            },
        )

        sidecar = episodic.with_name(f"{episodic.stem}_eval.json")
        on_disk = json.loads(sidecar.read_text(encoding="utf-8"))
        assert "cataract-101" in on_disk["overall"]["datasets"]
        assert "cataract101" not in on_disk["overall"]["datasets"]
        assert "cataract-101" in on_disk["demo-model"]["datasets"]


class TestBatchRunnerWithBenchmark:
    """Integration test: run the batch runner against SurgKnowBench."""

    def test_full_run_with_scripted_agent(self):
        from surgagent.runners.batch import BatchRunner
        from surgagent.agents.base import BaseAgent
        from surgagent.agents.structured_output.base import LLMResponse

        class ScriptedAgent(BaseAgent):
            """Always calls lookup then submit."""
            _step = 0

            def reset(self):
                super().reset()
                self._step = 0

            def _call_llm(self, messages, **_):
                self._step += 1
                if self._step == 1:
                    return LLMResponse(content='{"action": "lookup", "params": {"keyword": "cholecystectomy"}}'), {}
                return LLMResponse(content='{"action": "submit", "params": {"answer": "gallbladder"}}'), {}

        benchmark = SurgKnowBench(BenchmarkConfig(
            env_kwargs={"condition": "C0", "visual_config": "V0"},
        ))
        env = benchmark.make_env()
        agent = ScriptedAgent()

        runner = BatchRunner(env=env, agent=agent, verbose=False)
        tasks = benchmark.load_tasks(split="test")[:2]  # small subset for speed
        results = runner.run(tasks=tasks)

        assert len(results) == 2
        for r in results:
            assert "reward" in r
            assert "trajectory" in r
            assert "steps" in r

    def test_run_appends_each_episode_and_saves_config_snapshots(self, tmp_path):
        from surgagent.runners.batch import BatchRunner
        from surgagent.agents.base import BaseAgent
        from surgagent.agents.structured_output.base import LLMResponse
        from types import SimpleNamespace

        class StubEnv:
            """Minimal environment stub for BatchRunner persistence tests."""

            def __init__(self):
                self.max_steps = 3
                self.env_config = {
                    "condition": "C0",
                    "visual_config": "V0",
                    "toolbox": {"tools": ["perceive"]},
                    "kb": {"enabled": False},
                }
                self.chat = SimpleNamespace(full_messages=[])
                self._current_task = None

            def reset(self, options=None):
                self._current_task = dict((options or {}).get("task", {}))
                self.chat.full_messages = [{"role": "user", "content": self._current_task.get("goal", "")}]
                return {
                    "goal": self._current_task.get("goal", ""),
                    "available_tools": [{"name": "submit", "description": "Submit", "parameters": []}],
                }, {}

            def step(self, action, **params):
                self.chat.full_messages.append({"role": "assistant", "content": action})
                answer = params.get("answer", "")
                reward = 1.0 if answer == self._current_task.get("answer") else 0.0
                return {"goal": self._current_task.get("goal", "")}, reward, True, False, {"tool_success": True}

            def close(self):
                return None

        class ScriptedAgent(BaseAgent):
            """Always submit the known answer so each task finishes in one step."""

            def __init__(self):
                super().__init__(config={
                    "model": "unit-test-model",
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "max_frames": 8,
                })

            def _call_llm(self, messages, **_):
                return LLMResponse(
                    content='{"action": "submit", "params": {"answer": "gallbladder"}}'
                ), {}

        env = StubEnv()
        agent = ScriptedAgent()
        runner = BatchRunner(env=env, agent=agent, verbose=False)

        output_path = tmp_path / "batch_results.jsonl"
        tasks = [
            {"id": "task-0", "goal": "Question 0", "answer": "gallbladder"},
            {"id": "task-1", "goal": "Question 1", "answer": "gallbladder"},
        ]
        results = runner.run(tasks=tasks, output_path=output_path)
        env.close()

        assert len(results) == 2
        lines = output_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2

        first_record = json.loads(lines[0])
        assert first_record["metadata"]["agent_config"]["model"] == "unit-test-model"
        assert first_record["metadata"]["agent_config"]["max_frames"] == 8
        assert first_record["metadata"]["env_config"]["condition"] == "C0"
        assert first_record["metadata"]["env_config"]["visual_config"] == "V0"
        assert first_record["metadata"]["env_config"]["toolbox"]["tools"] == ["perceive"]
        assert first_record["metadata"]["env_config"]["kb"]["enabled"] is False

    def test_run_resumes_from_existing_jsonl(self, tmp_path):
        from surgagent.runners.batch import BatchRunner
        from surgagent.agents.base import BaseAgent
        from surgagent.agents.structured_output.base import LLMResponse
        from types import SimpleNamespace

        class StubEnv:
            """Minimal environment stub for BatchRunner resume tests."""

            def __init__(self):
                self.max_steps = 3
                self.env_config = {
                    "condition": "C0",
                    "visual_config": "V0",
                    "toolbox": {"tools": ["perceive"]},
                    "kb": {"enabled": False},
                }
                self.chat = SimpleNamespace(full_messages=[])
                self._current_task = None

            def reset(self, options=None):
                self._current_task = dict((options or {}).get("task", {}))
                self.chat.full_messages = [{"role": "user", "content": self._current_task.get("goal", "")}]
                return {
                    "goal": self._current_task.get("goal", ""),
                    "available_tools": [{"name": "submit", "description": "Submit", "parameters": []}],
                }, {}

            def step(self, action, **params):
                self.chat.full_messages.append({"role": "assistant", "content": action})
                answer = params.get("answer", "")
                reward = 1.0 if answer == self._current_task.get("answer") else 0.0
                return {"goal": self._current_task.get("goal", "")}, reward, True, False, {"tool_success": True}

            def close(self):
                return None

        class CountingAgent(BaseAgent):
            """Count model calls so the test can verify resume skipped finished tasks."""

            def __init__(self):
                super().__init__(config={"model": "resume-test-model"})
                self.calls = 0

            def reset(self):
                super().reset()

            def _call_llm(self, messages, **_):
                self.calls += 1
                return LLMResponse(
                    content='{"action": "submit", "params": {"answer": "gallbladder"}}'
                ), {}

        output_path = tmp_path / "resume_results.jsonl"
        tasks = [
            {"id": "task-0", "goal": "Question 0", "answer": "gallbladder"},
            {"id": "task-1", "goal": "Question 1", "answer": "gallbladder"},
        ]

        env = StubEnv()
        agent = CountingAgent()
        runner = BatchRunner(env=env, agent=agent, verbose=False)
        first_results = runner.run(tasks=tasks[:1], output_path=output_path)
        env.close()

        assert len(first_results) == 1
        assert agent.calls == 1

        env = StubEnv()
        resume_agent = CountingAgent()
        resume_runner = BatchRunner(env=env, agent=resume_agent, verbose=False)
        resumed_results = resume_runner.run(tasks=tasks, output_path=output_path)
        env.close()

        assert len(resumed_results) == 2
        assert resume_agent.calls == 1
        lines = output_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        assert [json.loads(line)["task_id"] for line in lines] == [tasks[0]["id"], tasks[1]["id"]]

    def test_full_run_with_cholect50_tool_tasks(self):
        from surgagent.runners.batch import BatchRunner
        from surgagent.agents.base import BaseAgent
        from surgagent.agents.structured_output.base import LLMResponse

        class ScriptedAgent(BaseAgent):
            _step = 0

            def reset(self):
                super().reset()
                self._step = 0

            def _call_llm(self, messages, **_):
                self._step += 1
                if self._step == 1:
                    return LLMResponse(content='{"action": "lookup", "params": {"keyword": "grasper"}}'), {}
                return LLMResponse(content='{"action": "submit", "params": {"answer": "grasper"}}'), {}

        data_root = Path(__file__).resolve().parent.parent / "data"
        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholect50",
            task_filter={"task": "tool_detection"},
            max_tasks=1,  # repo only has 000016.png; use 1 to pass on fresh clone
        ))
        env = benchmark.make_env()
        agent = ScriptedAgent()

        runner = BatchRunner(env=env, agent=agent, verbose=False)
        tasks = benchmark.load_tasks(split="val")
        if not tasks:
            pytest.skip("CholecT50 tool_detection data not found")
        results = runner.run(tasks=tasks)

        assert len(results) == 1
        for r in results:
            assert "reward" in r
            assert "trajectory" in r
            assert "steps" in r

    def test_task_to_env_obs_has_media_and_goal(self):
        """Verify Task -> env.reset -> obs: goal, media, context are passed correctly (no model call)."""
        data_root = Path(__file__).resolve().parent.parent / "data"
        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholect50",
            task_filter={"task": "tool_detection", "media_mode": "image"},
            max_tasks=1,
        ))
        env = benchmark.make_env()
        tasks = benchmark.load_tasks(split="val")
        if not tasks:
            pytest.skip("CholecT50 data not found")
        task = tasks[0]
        obs, info = env.reset(options={"task": task.to_payload()})
        assert "goal" in obs and len(obs["goal"]) > 0
        assert "media" in obs and len(obs["media"]) > 0
        media0 = obs["media"][0]
        assert media0.get("kind") == "image"
        assert "path" in media0
        assert Path(media0["path"]).is_file(), f"Media path does not exist: {media0['path']}"
        assert "metadata" in obs
        assert obs["metadata"].get("task") == "tool_detection"
        env.close()

    def test_reward_correct_answer_vs_wrong(self):
        """Verify submit: correct answer -> reward 1.0, wrong answer -> reward 0.0."""
        data_root = Path(__file__).resolve().parent.parent / "data"
        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholect50",
            task_filter={"task": "tool_detection", "media_mode": "image"},
            max_tasks=1,
        ))
        env = benchmark.make_env()
        tasks = benchmark.load_tasks(split="val")
        if not tasks:
            pytest.skip("CholecT50 data not found")
        task = tasks[0]
        ground_truth = task.answer or ""

        # Correct answer
        obs, _ = env.reset(options={"task": task.to_payload()})
        _, reward, term, trunc, info = env.step("submit", answer=ground_truth)
        assert term
        assert reward == 1.0

        # Wrong answer
        obs, _ = env.reset(options={"task": task.to_payload()})
        _, reward, term, trunc, info = env.step("submit", answer="wrong_answer_xyz")
        assert term
        assert reward == 0.0
        env.close()

    def test_full_run_with_scripted_no_tool_agent(self):
        from surgagent.runners.batch import BatchRunner
        from surgagent.agents.base import BaseAgent
        from surgagent.agents.structured_output.base import LLMResponse

        class ScriptedNoToolAgent(BaseAgent):
            def __init__(self):
                super().__init__(config={"n_retries": 1, "no_tool": True})

            def _call_llm(self, messages, **_):
                return LLMResponse(content='{"answer": "gallbladder"}'), {}

        benchmark = SurgKnowBench(BenchmarkConfig(
            env_id="SurgAgentGym/SurgAgentGymNoToolEnv-v0",
        ))
        env = benchmark.make_env()
        agent = ScriptedNoToolAgent()

        runner = BatchRunner(env=env, agent=agent, verbose=False)
        tasks = [{"id": "no-tool-0", "goal": "Identify the visible organ.", "answer": "gallbladder"}]
        results = runner.run(tasks=tasks)

        assert len(results) == 1
        assert results[0]["steps"] == 1
        assert results[0]["reward"] == 1.0
        assert results[0]["trajectory"][0]["action"] is None
        assert results[0]["trajectory"][0]["direct_answer"] == "gallbladder"
        assert results[0]["metadata"]["env_config"]["mode"] == "no_tool"
        assert results[0]["metadata"]["env_config"]["toolbox"]["tools"] == []
        assert results[0]["metadata"]["env_config"]["kb"]["enabled"] is False

    def test_full_run_with_scripted_vllm_agent(self):
        from surgagent.agents.structured_output.base import LLMResponse
        from surgagent.agents.vllm_agent import VLLMAgent
        from surgagent.core.schema import EpisodeRecord
        from surgagent.runners.batch import BatchRunner

        class ScriptedVLLMAgent(VLLMAgent):
            def __init__(self):
                super().__init__(config={
                    "model": "Qwen/Qwen2.5-VL-3B-Instruct",
                    "vision": True,
                    "n_retries": 1,
                })
                self._step = 0

            def reset(self):
                super().reset()
                self._step = 0

            def _build_client(self):
                return object()

            def _call_llm(self, messages, **_):
                self._step += 1
                if self._step == 1:
                    return LLMResponse(
                        content='{"action": "lookup", "params": {"keyword": "cholecystectomy"}}'
                    ), {}
                return LLMResponse(
                    content='{"action": "submit", "params": {"answer": "gallbladder"}}'
                ), {}

        benchmark = SurgKnowBench()
        env = benchmark.make_env()
        agent = ScriptedVLLMAgent()

        runner = BatchRunner(env=env, agent=agent, verbose=False)
        tasks = benchmark.load_tasks(split="test")[:1]
        results = runner.run(tasks=tasks)
        env.close()

        assert len(results) == 1
        record = results[0]
        assert isinstance(record, EpisodeRecord)
        assert record.n_steps == 2
        assert record.steps[-1].action is not None
        assert record.steps[-1].action.action == "submit"
        assert isinstance(record.chat, list)
        # The current BatchRunner persists ``env.chat.full_messages``, which
        # records tool execution turns rather than the agent's private prompt transcript.
        assert any(msg["role"] in {"assistant", "tool"} for msg in record.chat)

    def test_full_run_with_openai_agent_cholect50(self):
        """Run BatchRunner with real OpenAI API agent. Skips when no API key; for mentor to run after config.

        Success: agent receives task and returns an answer (results have reward, trajectory, steps).
        To run: export OPENAI_API_KEY=sk-... then:
          pytest tests/test_benchmark.py::TestBatchRunnerWithBenchmark::test_full_run_with_openai_agent_cholect50 -v
        Or full batch (run from project root; use --max-tasks 1 if only sample frame exists):
          python scripts/run_batch.py --benchmark SurgKnowBench --agent openai --model gpt-4o-mini --data-path data --dataset cholect50 --task tool_detection --split val --max-tasks 1 --output results/cholect50_openai.jsonl
        """
        if not os.environ.get("OPENAI_API_KEY"):
            pytest.skip(
                "OPENAI_API_KEY not set. To run: export OPENAI_API_KEY=sk-..."
            )
        from surgagent.agents.openai_agent import OpenAIAgent
        from surgagent.runners.batch import BatchRunner

        data_root = Path(__file__).resolve().parent.parent / "data"
        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholect50",
            task_filter={"task": "tool_detection", "media_mode": "image"},
            max_tasks=1,
        ))
        env = benchmark.make_env()
        agent = OpenAIAgent(config={
            "model": "gpt-4o-mini",
            "temperature": 0.0,
            "max_tokens": 256,
        })
        runner = BatchRunner(env=env, agent=agent, verbose=True)
        tasks = benchmark.load_tasks(split="val")
        if not tasks:
            pytest.skip("CholecT50 data not found")
        results = runner.run(tasks=tasks[:1])
        assert len(results) == 1
        r = results[0]
        assert "reward" in r
        assert "trajectory" in r
        assert "steps" in r
        assert len(r["trajectory"]) > 0, "agent should produce at least one step"

    def test_full_run_with_openai_agent_cholec80_cvs(self):
        """Optional OpenAI integration: one Cholec80-CVS ``cvs_assessment`` task (multimodal).

        Requires ``data/cholec80-CVS/test/cvs_assessment.jsonl`` (or change ``load_tasks(split=...)``
        to ``"train"`` if you only have train). **Frames:** expanded ``media`` must exist under
        ``data/cholec80/frames/videoXX/...`` (shared with cholec80) or images may be skipped silently.


        Run::

          export OPENAI_API_KEY=sk-...
          pytest tests/test_benchmark.py::TestBatchRunnerWithBenchmark::test_full_run_with_openai_agent_cholec80_cvs -v

        Or CLI::

          python scripts/run_batch.py \\
            --benchmark SurgKnowBench --agent openai --model gpt-4o-mini \\
            --data-path data --dataset cholec80-CVS --task cvs_assessment \\
            --split test --max-tasks 1 --output results/cvs_openai.jsonl
        """
        if not os.environ.get("OPENAI_API_KEY"):
            pytest.skip(
                "OPENAI_API_KEY not set. To run: export OPENAI_API_KEY=sk-..."
            )
        from surgagent.agents.openai_agent import OpenAIAgent
        from surgagent.runners.batch import BatchRunner

        data_root = Path(__file__).resolve().parent.parent / "data"
        jsonl = data_root / "cholec80-CVS" / "test" / "cvs_assessment.jsonl"
        if not jsonl.exists():
            pytest.skip("Cholec80-CVS test JSONL not found: data/cholec80-CVS/test/cvs_assessment.jsonl")

        benchmark = SurgKnowBench(BenchmarkConfig(
            data_path=data_root,
            dataset="cholec80-CVS",
            task_filter={"task": "cvs_assessment"},
            max_tasks=1,
        ))
        env = benchmark.make_env()
        agent = OpenAIAgent(config={
            "model": "gpt-4o-mini",
            "temperature": 0.0,
            "max_tokens": 512,
        })
        runner = BatchRunner(env=env, agent=agent, verbose=True)
        tasks = benchmark.load_tasks(split="test")
        if not tasks:
            pytest.skip("Cholec80-CVS: no tasks loaded (empty split?)")
        results = runner.run(tasks=tasks[:1])
        assert len(results) == 1
        r = results[0]
        assert "reward" in r
        assert "trajectory" in r
        assert "steps" in r
        assert len(r["trajectory"]) > 0, "agent should produce at least one step"
