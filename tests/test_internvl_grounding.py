"""Tests for :class:`InternVLGroundingContract` — the InternVL2.x / 3.x
native grounding path (``<ref>…</ref><box>[[...], [...]]</box>`` → our
canonical ``[{bbox_2d, label}, …]`` JSON shape)."""

from __future__ import annotations

import json

import pytest

from benchmarks.grounding_normalization import (
    INTERNVL_NORMALIZED_1000,
    KNOWN_GROUNDING_CONVENTIONS,
    rewrite_predictions_for_qwen_grounding,
)
from surgagent.agents.structured_output.base import LLMResponse, ParsedText
from surgagent.agents.structured_output.internvl_grounding import (
    InternVLGroundingContract,
    _parse_ref_box_output,
)
from surgagent.core.schema import ActionParseError


def _response(content: str) -> LLMResponse:
    return LLMResponse(content=content)


# ─── Parser — canonical ref/box format ──────────────────────────────────

def test_parse_single_ref_single_box():
    items = _parse_ref_box_output(
        "<ref>grasper</ref><box>[[100, 200, 300, 400]]</box>"
    )
    assert items == [
        {"bbox_2d": [100.0, 200.0, 300.0, 400.0], "label": "grasper"}
    ]


def test_parse_single_ref_multiple_boxes():
    # InternVL's canonical same-class-multi-instance shape
    items = _parse_ref_box_output(
        "<ref>grasper</ref><box>[[100, 200, 300, 400], [500, 600, 700, 800]]</box>"
    )
    assert items == [
        {"bbox_2d": [100.0, 200.0, 300.0, 400.0], "label": "grasper"},
        {"bbox_2d": [500.0, 600.0, 700.0, 800.0], "label": "grasper"},
    ]


def test_parse_multiple_refs_in_one_response():
    items = _parse_ref_box_output(
        "<ref>grasper</ref><box>[[100, 200, 300, 400]]</box>"
        "<ref>hook</ref><box>[[500, 600, 700, 800]]</box>"
    )
    assert items == [
        {"bbox_2d": [100.0, 200.0, 300.0, 400.0], "label": "grasper"},
        {"bbox_2d": [500.0, 600.0, 700.0, 800.0], "label": "hook"},
    ]


def test_parse_tolerates_whitespace_and_newlines():
    items = _parse_ref_box_output("""
    <ref> grasper </ref> <box> [[100,200,300,400],
                                [500, 600,
                                 700, 800]] </box>
    """)
    assert len(items) == 2
    assert items[0]["label"] == "grasper"
    assert items[0]["bbox_2d"] == [100.0, 200.0, 300.0, 400.0]
    assert items[1]["bbox_2d"] == [500.0, 600.0, 700.0, 800.0]


def test_parse_tolerates_missing_open_box_tag():
    # Occasionally InternVL emits the content without ``<box>`` opener but
    # with the ``[[...]]`` structure intact. Parser should still extract.
    items = _parse_ref_box_output(
        "<ref>scissors</ref>[[50, 60, 70, 80]]</box>"
    )
    assert items == [
        {"bbox_2d": [50.0, 60.0, 70.0, 80.0], "label": "scissors"}
    ]


def test_parse_unwrapped_name_box_fallback():
    # When the model abandons ref/box tags entirely and emits ``name[[...]]``
    # (seen on prompt variants), parser falls through to the unwrapped
    # pattern.
    items = _parse_ref_box_output(
        "grasper[[100, 200, 300, 400]]"
    )
    assert items == [
        {"bbox_2d": [100.0, 200.0, 300.0, 400.0], "label": "grasper"}
    ]


def test_parse_empty_when_no_ref_box_found():
    # Free prose with no tags → empty list, not an error. Our contract
    # returns a ParsedText with text="[]" in that case.
    assert _parse_ref_box_output(
        "I don't see any surgical instrument in this image."
    ) == []


def test_parse_skips_malformed_quad():
    # Quadruple with <4 numbers is dropped; valid ones kept.
    items = _parse_ref_box_output(
        "<ref>grasper</ref><box>[[100, 200, 300], [10, 20, 30, 40]]</box>"
    )
    assert items == [
        {"bbox_2d": [10.0, 20.0, 30.0, 40.0], "label": "grasper"}
    ]


# ─── Contract integration ──────────────────────────────────────────────

def test_contract_coord_convention_marker():
    assert InternVLGroundingContract.COORD_CONVENTION == INTERNVL_NORMALIZED_1000
    assert INTERNVL_NORMALIZED_1000 in KNOWN_GROUNDING_CONVENTIONS


def test_contract_no_guided_decoding():
    c = InternVLGroundingContract()
    # Grounding-mode default: no guided_json (xgrammar can't constrain
    # InternVL's ref/box syntax).
    assert c.request_kwargs([]) == {}


def test_contract_leaves_system_prompt_empty_on_grounding():
    c = InternVLGroundingContract()
    # No runtime context yet → defaults to grounding mode, empty suffix.
    assert c.system_prompt_suffix([]) == ""


def test_contract_parses_grounding_response():
    c = InternVLGroundingContract()
    r = c.parse(_response(
        "<ref>grasper</ref><box>[[100, 200, 300, 400]]</box>"
    ))
    assert isinstance(r, ParsedText)
    assert json.loads(r.text) == [
        {"bbox_2d": [100.0, 200.0, 300.0, 400.0], "label": "grasper"}
    ]


def test_contract_parses_empty_response_as_empty_list():
    # InternVL emitting just "none" or blank = no instrument visible.
    c = InternVLGroundingContract()
    r = c.parse(_response("none"))
    assert isinstance(r, ParsedText)
    assert json.loads(r.text) == []


def test_contract_returns_parsed_text_not_error_on_prose():
    # Unlike the Qwen contract which errors on non-JSON, InternVL's
    # parse returns an empty list on prose-only responses (conservative:
    # "model said nothing parseable" = no detections).
    c = InternVLGroundingContract()
    r = c.parse(_response("Just some prose, no coordinates."))
    assert isinstance(r, ParsedText)
    assert json.loads(r.text) == []


def test_contract_falls_back_to_direct_answer_on_non_grounding_task():
    # Dataset-wide sweep: phase_recognition task under the same run must
    # go through the VLLMDirectAnswerContract fallback instead of our
    # ref/box parse.
    c = InternVLGroundingContract()
    obs = {
        "goal": "ORIGINAL template for phase_recognition",
        "metadata": {
            "dataset": "cholect50",
            "task": "phase_recognition",
            "surgery_type": "laparoscopic cholecystectomy",
        },
    }
    c.set_runtime_context(obs)
    # Goal NOT swapped to InternVL grounding prompt.
    assert obs["goal"] == "ORIGINAL template for phase_recognition"

    # DirectAnswer-style response parses through fallback.
    r = c.parse(_response('{"answer": "preparation"}'))
    assert isinstance(r, ParsedText)
    assert r.text == "preparation"


def test_contract_grounding_task_swaps_goal(tmp_path):
    # Set up a minimal data_root with the InternVL template + shared
    # labels file.
    (tmp_path / "cholect50" / "templates").mkdir(parents=True)
    (tmp_path / "cholect50" / "labels").mkdir(parents=True)
    (tmp_path / "cholect50" / "templates" / "tool_localization_internvl.txt").write_text(
        "Locate instruments during {surgery_type}. Labels: {labels}. Output ref/box.",
        encoding="utf-8",
    )
    (tmp_path / "cholect50" / "labels" / "tool_localization.txt").write_text(
        "grasper\nhook\n", encoding="utf-8",
    )
    c = InternVLGroundingContract()
    c.set_data_root(tmp_path)

    obs = {
        "goal": "ORIGINAL",
        "metadata": {
            "dataset": "cholect50",
            "task": "tool_localization",
            "surgery_type": "laparoscopic cholecystectomy",
        },
    }
    c.set_runtime_context(obs)
    assert "ORIGINAL" not in obs["goal"]
    assert "laparoscopic cholecystectomy" in obs["goal"]
    assert "grasper\nhook" in obs["goal"]
    assert "ref/box" in obs["goal"]


# ─── Eval-time dispatch ────────────────────────────────────────────────

def test_rewrite_normalizes_internvl_grounding_records():
    record = {
        "task_id": "internvl-test",
        "metadata": {
            "prediction": json.dumps([
                {"bbox_2d": [0, 0, 1000, 1000], "label": "grasper"},
            ]),
            "ground_truth": "[]",
            "agent_config": {
                "bbox_convention": INTERNVL_NORMALIZED_1000,
                "bbox_smart_resize_factor": 28,
            },
        },
    }
    n = rewrite_predictions_for_qwen_grounding([record])
    assert n == 1
    pred = json.loads(record["metadata"]["prediction"])
    assert pred == [
        {"instrument": "grasper", "x1": 0.0, "y1": 0.0, "w": 1.0, "h": 1.0}
    ]


def test_rewrite_skips_internvl_non_grounding_predictions():
    # Same fallback guard as the Qwen path: phase_recognition records
    # carrying the run-level flag must not be overwritten with [].
    record = {
        "task_id": "phase-task",
        "metadata": {
            "prediction": "preparation",
            "ground_truth": "preparation",
            "agent_config": {
                "bbox_convention": INTERNVL_NORMALIZED_1000,
                "bbox_smart_resize_factor": 28,
            },
        },
    }
    n = rewrite_predictions_for_qwen_grounding([record])
    assert n == 0
    assert record["metadata"]["prediction"] == "preparation"
