"""Unit tests for Qwen3-VL native-grounding contract + eval-time normalisation.

Covers the three parts that keep Mode A (``--contract qwen_grounding``,
``--no-tool``) behaving correctly end-to-end:

* ``QwenGroundingContract`` parses Qwen's JSON array verbatim (no coord
  math, no vocabulary enforcement).
* ``smart_resize`` matches the Qwen2-VL / Qwen3-VL factor-of-28 snapping
  rule for representative image sizes.
* ``rewrite_predictions_for_qwen_grounding`` rewrites only the records
  flagged with ``bbox_convention="qwen_pixel_resized"`` and leaves the
  other records untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from benchmarks.grounding_normalization import (
    QWEN_NORMALIZED_1000,
    QWEN_PIXEL_RESIZED,
    build_task_media_index,
    normalize_qwen_bbox_prediction,
    record_has_qwen_convention,
    rewrite_predictions_for_qwen_grounding,
    smart_resize,
)
from surgagent.agents.structured_output.base import LLMResponse, ParsedText
from surgagent.agents.structured_output.qwen_grounding import (
    Qwen25VLGroundingContract,
    QwenGroundingContract,
)
from surgagent.core.schema import ActionParseError


# ─── Contract parse ─────────────────────────────────────────────────────

def _response(content: str) -> LLMResponse:
    return LLMResponse(content=content)


def test_contract_parses_plain_json_array():
    c = QwenGroundingContract()
    r = c.parse(_response(
        '[{"bbox_2d": [10, 20, 30, 40], "label": "grasper"}]'
    ))
    assert isinstance(r, ParsedText)
    payload = json.loads(r.text)
    assert payload == [{"bbox_2d": [10, 20, 30, 40], "label": "grasper"}]


def test_contract_parses_empty_array():
    c = QwenGroundingContract()
    r = c.parse(_response("[]"))
    assert isinstance(r, ParsedText)
    assert json.loads(r.text) == []


def test_contract_strips_think_block():
    c = QwenGroundingContract()
    r = c.parse(_response(
        "<think>I see one grasper near the center.</think>\n"
        '[{"bbox_2d": [1, 2, 3, 4], "label": "grasper"}]'
    ))
    assert isinstance(r, ParsedText)
    assert json.loads(r.text) == [
        {"bbox_2d": [1, 2, 3, 4], "label": "grasper"},
    ]


def test_contract_strips_code_fence():
    c = QwenGroundingContract()
    r = c.parse(_response(
        "```json\n"
        '[{"bbox_2d": [0, 0, 1, 1], "label": "hook"}]\n'
        "```"
    ))
    assert isinstance(r, ParsedText)
    assert json.loads(r.text) == [
        {"bbox_2d": [0, 0, 1, 1], "label": "hook"},
    ]


def test_contract_extracts_json_from_surrounding_prose():
    c = QwenGroundingContract()
    r = c.parse(_response(
        'Here are the instruments I detected:\n'
        '[{"bbox_2d": [100, 200, 300, 400], "label": "clipper"}]\n'
        'End of response.'
    ))
    assert isinstance(r, ParsedText)
    assert json.loads(r.text) == [
        {"bbox_2d": [100, 200, 300, 400], "label": "clipper"},
    ]


def test_contract_rejects_non_array_top_level():
    c = QwenGroundingContract()
    r = c.parse(_response('{"bbox_2d": [1, 2, 3, 4], "label": "grasper"}'))
    assert isinstance(r, ActionParseError)


def test_contract_rejects_unparseable():
    c = QwenGroundingContract()
    r = c.parse(_response("not even close to json"))
    assert isinstance(r, ActionParseError)


def test_contract_coord_convention_markers():
    # Qwen3-VL default: [0, 1000] normalised frame.
    assert QwenGroundingContract.COORD_CONVENTION == QWEN_NORMALIZED_1000
    # Qwen2.5-VL: resized pixel coords per arXiv:2502.13923.
    assert Qwen25VLGroundingContract.COORD_CONVENTION == QWEN_PIXEL_RESIZED
    # Template suffix: both variants share ``_qwen.txt`` — the coord
    # convention is stamped via metadata, not re-announced in the prompt
    # (Qwen2.5-VL and Qwen3-VL each emit their trained convention regardless
    # of what the prompt says).
    assert QwenGroundingContract.TEMPLATE_SUFFIX == "qwen"
    assert Qwen25VLGroundingContract.TEMPLATE_SUFFIX == "qwen"
    # Factor: 32 for Qwen3-VL base (patch_size=16 × merge_size=2),
    # 28 for Qwen2/2.5-VL subclass (patch_size=14 × merge_size=2).
    assert QwenGroundingContract.SMART_RESIZE_FACTOR == 32
    assert Qwen25VLGroundingContract.SMART_RESIZE_FACTOR == 28


def test_contract_no_guided_decoding():
    c = QwenGroundingContract()
    assert c.request_kwargs([]) == {}


def test_contract_leaves_system_prompt_empty():
    # Mode A instructions live on the user turn (via set_runtime_context
    # rewriting ``observation["goal"]``) because Qwen3-VL-Thinking obeys
    # user-turn instructions more reliably than a system suffix. The
    # contract therefore inherits the default empty system prompt suffix.
    c = QwenGroundingContract()
    assert c.system_prompt_suffix([]) == ""


def test_contract_parses_thinking_with_no_open_tag():
    # vLLM's Qwen3-VL-Thinking reasoning parser frequently returns the
    # reasoning prose WITHOUT the opening ``<think>`` tag; only the
    # closing ``</think>`` remains. Parse must recover in that case.
    c = QwenGroundingContract()
    r = c.parse(_response(
        "So let's see, there's a grasper in the image.\n"
        "Coordinates roughly at x=100 y=50 ...\n"
        "</think>\n\n"
        '[{"bbox_2d": [100, 50, 200, 150], "label": "grasper"}]'
    ))
    assert isinstance(r, ParsedText), f"expected ParsedText, got {r!r}"
    assert json.loads(r.text) == [
        {"bbox_2d": [100, 50, 200, 150], "label": "grasper"}
    ]


def test_contract_reasoning_off_stores_none():
    # Default reasoning_mode is "off" — the ``<think>`` prose is visible
    # in ``raw_response`` (for debugging) but NOT reflected in the parsed
    # ``reasoning`` field.
    c = QwenGroundingContract()
    r = c.parse(_response(
        "<think>I see a grasper in the upper right.</think>\n"
        '[{"bbox_2d": [10, 20, 30, 40], "label": "grasper"}]'
    ))
    assert isinstance(r, ParsedText)
    assert r.reasoning is None


def test_contract_reasoning_on_captures_think_block():
    # When reasoning_mode is "on" the Thinking model's prose is captured
    # into ParsedText.reasoning so StepRecord.reasoning / chat exporters
    # can read it back. Both open+close and close-only shapes work.
    c = QwenGroundingContract()
    c.set_reasoning_mode("on")
    r = c.parse(_response(
        "<think>Looking at the grasper near the top.</think>\n"
        '[{"bbox_2d": [10, 20, 30, 40], "label": "grasper"}]'
    ))
    assert isinstance(r, ParsedText)
    assert r.reasoning == "Looking at the grasper near the top."

    # Close-only (vLLM Thinking parser dropped the opener)
    r2 = c.parse(_response(
        "So there's a grasper in the frame, tip around x=15.\n"
        "</think>\n"
        '[{"bbox_2d": [10, 20, 30, 40], "label": "grasper"}]'
    ))
    assert isinstance(r2, ParsedText)
    assert r2.reasoning is not None
    assert "grasper" in r2.reasoning
    assert "tip around" in r2.reasoning


def test_contract_falls_back_to_direct_answer_on_non_grounding_task():
    # In a dataset-wide sweep, phase_recognition / tool_detection etc.
    # share the same ``--contract qwen_grounding`` CLI flag as
    # tool_localization. Those tasks must NOT go through Qwen grounding
    # parse — the contract delegates to a VLLMDirectAnswerContract
    # fallback which produces the standard ``{answer: ...}`` JSON.
    c = QwenGroundingContract()

    # Declare a non-grounding task via set_runtime_context.
    obs = {
        "goal": "ORIGINAL template for phase_recognition",
        "metadata": {
            "dataset": "cholect50",
            "task": "phase_recognition",
            "surgery_type": "laparoscopic cholecystectomy",
        },
    }
    c.set_runtime_context(obs)

    # Goal stays untouched (no Qwen template swap on non-grounding task)
    assert obs["goal"] == "ORIGINAL template for phase_recognition"

    # Parse a DirectAnswer-style response — it must go through the
    # fallback, producing a valid ParsedText rather than raising on the
    # grounding schema check.
    response = _response('{"answer": "preparation"}')
    r = c.parse(response)
    assert isinstance(r, ParsedText)
    assert r.text == "preparation"


def test_contract_grounding_parse_still_works_on_localization(tmp_path):
    # Inverse direction: after declaring a grounding task, the contract
    # uses its native bbox parse (not the fallback).
    (tmp_path / "cholect50" / "templates").mkdir(parents=True)
    (tmp_path / "cholect50" / "labels").mkdir(parents=True)
    (tmp_path / "cholect50" / "templates" / "tool_localization_qwen.txt").write_text(
        "qwen prompt", encoding="utf-8"
    )
    (tmp_path / "cholect50" / "labels" / "tool_localization.txt").write_text(
        "grasper\n", encoding="utf-8"
    )

    c = QwenGroundingContract()
    c.set_data_root(tmp_path)
    obs = {
        "goal": "x",
        "metadata": {"dataset": "cholect50", "task": "tool_localization"},
    }
    c.set_runtime_context(obs)
    # Goal WAS swapped to the Qwen grounding prompt
    assert "qwen prompt" in obs["goal"]
    # Parse is grounding-style JSON array
    r = c.parse(_response(
        '[{"bbox_2d": [10, 20, 30, 40], "label": "grasper"}]'
    ))
    assert isinstance(r, ParsedText)
    assert json.loads(r.text) == [
        {"bbox_2d": [10, 20, 30, 40], "label": "grasper"}
    ]


def test_fallback_system_prompt_suffix_nonempty_on_non_grounding():
    # The fallback VLLMDirectAnswerContract emits a non-empty system
    # suffix describing the answer schema. QwenGroundingContract should
    # expose that when delegating.
    c = QwenGroundingContract()
    obs = {"metadata": {"dataset": "cholect50", "task": "phase_recognition"}}
    c.set_runtime_context(obs)
    suffix = c.system_prompt_suffix([])
    assert suffix  # non-empty — DirectAnswer adds schema instructions


def test_contract_reasoning_on_without_think_returns_none():
    # Instruct / non-thinking variants produce no ``</think>`` at all —
    # even with reasoning_mode=on, there is no reasoning text to capture.
    c = QwenGroundingContract()
    c.set_reasoning_mode("on")
    r = c.parse(_response(
        '[{"bbox_2d": [10, 20, 30, 40], "label": "grasper"}]'
    ))
    assert isinstance(r, ParsedText)
    assert r.reasoning is None


# ─── Goal rewriting via set_runtime_context ─────────────────────────────

def test_contract_rewrites_goal_for_cholect50_tool_localization(tmp_path):
    # Build a minimal ``data_root`` with the Qwen template + labels.
    (tmp_path / "cholect50" / "templates").mkdir(parents=True)
    (tmp_path / "cholect50" / "labels").mkdir(parents=True)
    (tmp_path / "cholect50" / "templates" / "tool_localization_qwen.txt").write_text(
        "Detect in {surgery_type}. Labels:\n{labels}\nOutput JSON.",
        encoding="utf-8",
    )
    (tmp_path / "cholect50" / "labels" / "tool_localization.txt").write_text(
        "grasper\nhook\nscissors\n",
        encoding="utf-8",
    )

    c = QwenGroundingContract()
    c.set_data_root(tmp_path)

    obs = {
        "goal": "ORIGINAL goal text",
        "metadata": {
            "dataset": "cholect50",
            "task": "tool_localization",
            "surgery_type": "laparoscopic cholecystectomy",
        },
    }
    c.set_runtime_context(obs)

    assert "ORIGINAL" not in obs["goal"]
    assert "laparoscopic cholecystectomy" in obs["goal"]
    assert "grasper\nhook\nscissors" in obs["goal"]
    assert "Output JSON" in obs["goal"]


def test_contract_leaves_goal_untouched_for_unknown_task():
    c = QwenGroundingContract()
    obs = {
        "goal": "ORIGINAL goal text",
        "metadata": {"dataset": "heichole", "task": "action_recognition"},
    }
    c.set_runtime_context(obs)
    assert obs["goal"] == "ORIGINAL goal text"


def test_contract_leaves_goal_untouched_when_data_root_unset():
    c = QwenGroundingContract()
    obs = {
        "goal": "ORIGINAL goal text",
        "metadata": {"dataset": "cholect50", "task": "tool_localization"},
    }
    c.set_runtime_context(obs)
    assert obs["goal"] == "ORIGINAL goal text"


# ─── smart_resize ───────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "orig_hw, expected_divisible_by",
    [
        ((480, 854), 28),
        ((1080, 1920), 28),
        ((224, 224), 28),
    ],
)
def test_smart_resize_outputs_multiple_of_28(orig_hw, expected_divisible_by):
    h, w = orig_hw
    rh, rw = smart_resize(h, w)
    assert rh % expected_divisible_by == 0
    assert rw % expected_divisible_by == 0
    assert rh > 0 and rw > 0


def test_smart_resize_preserves_rough_aspect_ratio():
    # 16:9-ish (1920x1080) should stay wider than tall.
    rh, rw = smart_resize(1080, 1920)
    assert rw > rh
    orig_ratio = 1920 / 1080
    resized_ratio = rw / rh
    # Within 10% of original aspect ratio (rounding at factor=28 introduces
    # small drift).
    assert abs(resized_ratio - orig_ratio) / orig_ratio < 0.1


# ─── Prediction normalisation ──────────────────────────────────────────

def _make_frame(tmp_path: Path, name: str, w: int, h: int) -> Path:
    p = tmp_path / name
    Image.new("RGB", (w, h), color=(128, 128, 128)).save(p, format="JPEG")
    return p


def test_normalize_converts_1000frame_to_xywh_01():
    # Qwen3-VL emits coords in the [0, 1000] frame. A full-frame box
    # becomes (0, 0, 1, 1) in our GT schema.
    qwen_pred = json.dumps([
        {"bbox_2d": [0, 0, 1000, 1000], "label": "grasper"},
    ])
    out = normalize_qwen_bbox_prediction(qwen_pred)
    assert len(out) == 1
    box = out[0]
    assert box["instrument"] == "grasper"
    assert box["x1"] == pytest.approx(0.0, abs=1e-6)
    assert box["y1"] == pytest.approx(0.0, abs=1e-6)
    assert box["w"] == pytest.approx(1.0, abs=1e-6)
    assert box["h"] == pytest.approx(1.0, abs=1e-6)


def test_normalize_scales_midframe_box_correctly():
    # Half-width half-height centred box: should normalise to (0.25, 0.25, 0.5, 0.5).
    qwen_pred = [
        {"bbox_2d": [250, 250, 750, 750], "label": "grasper"},
    ]
    out = normalize_qwen_bbox_prediction(qwen_pred)
    assert out[0]["x1"] == pytest.approx(0.25)
    assert out[0]["y1"] == pytest.approx(0.25)
    assert out[0]["w"] == pytest.approx(0.5)
    assert out[0]["h"] == pytest.approx(0.5)


def test_normalize_clamps_and_sorts_corners():
    # Reversed corners + overshoot beyond [0, 1000].
    qwen_pred = [
        {"bbox_2d": [1050, 1050, -10, -10], "label": "hook"},
    ]
    out = normalize_qwen_bbox_prediction(qwen_pred)
    assert len(out) == 1
    box = out[0]
    assert box["x1"] == pytest.approx(0.0)
    assert box["y1"] == pytest.approx(0.0)
    assert box["w"] == pytest.approx(1.0, abs=1e-6)
    assert box["h"] == pytest.approx(1.0, abs=1e-6)


def test_normalize_drops_zero_area_boxes():
    qwen_pred = [
        {"bbox_2d": [100, 100, 100, 100], "label": "hook"},      # zero-area
        {"bbox_2d": [0, 0, 500, 500], "label": "grasper"},       # valid
    ]
    out = normalize_qwen_bbox_prediction(qwen_pred)
    assert len(out) == 1
    assert out[0]["instrument"] == "grasper"


def test_normalize_handles_empty():
    assert normalize_qwen_bbox_prediction("[]") == []
    assert normalize_qwen_bbox_prediction([]) == []
    assert normalize_qwen_bbox_prediction(None) == []


# ─── Record rewriting dispatch ─────────────────────────────────────────

def _qwen_record(task_id: str, prediction: list[dict], *, convention: str = QWEN_NORMALIZED_1000) -> dict:
    return {
        "task_id": task_id,
        "metadata": {
            "prediction": json.dumps(prediction),
            "ground_truth": "[]",
            "agent_config": {
                "bbox_convention": convention,
                "bbox_smart_resize_factor": 28,
            },
        },
    }


def _non_qwen_record(task_id: str, prediction: str) -> dict:
    return {
        "task_id": task_id,
        "metadata": {
            "prediction": prediction,
            "ground_truth": "[]",
            "agent_config": {"contract": "vllm_guided"},
        },
    }


def test_record_has_qwen_convention():
    assert record_has_qwen_convention(_qwen_record("t1", [])) is True
    assert record_has_qwen_convention(_non_qwen_record("t1", "[]")) is False
    assert record_has_qwen_convention({}) is False
    assert record_has_qwen_convention("not a record") is False


def test_rewrite_only_touches_qwen_records():
    qwen_record = _qwen_record(
        "t_qwen",
        [{"bbox_2d": [0, 0, 1000, 1000], "label": "grasper"}],
    )
    other_record = _non_qwen_record(
        "t_other",
        json.dumps([{"instrument": "hook", "x1": 0.1, "y1": 0.2, "w": 0.3, "h": 0.4}]),
    )

    n = rewrite_predictions_for_qwen_grounding([qwen_record, other_record])
    assert n == 1

    # Qwen record was normalised to [0,1] xywh schema via /1000.
    qwen_pred = json.loads(qwen_record["metadata"]["prediction"])
    assert qwen_pred == [
        {"instrument": "grasper", "x1": 0.0, "y1": 0.0, "w": 1.0, "h": 1.0}
    ]

    # Other record untouched — still the original string.
    other_pred = json.loads(other_record["metadata"]["prediction"])
    assert other_pred == [
        {"instrument": "hook", "x1": 0.1, "y1": 0.2, "w": 0.3, "h": 0.4}
    ]


def test_rewrite_ignores_image_path_args_for_qwen():
    # image_path / data_path are kept in the signature for backwards
    # compat but are unused — Qwen's [0,1000] frame is image-size agnostic.
    rec = _qwen_record(
        "t_qwen",
        [{"bbox_2d": [250, 250, 750, 750], "label": "grasper"}],
    )
    n = rewrite_predictions_for_qwen_grounding(
        [rec],
        task_media_index={"t_qwen": "/does/not/exist.jpg"},
        data_path="/also/does/not/exist",
    )
    assert n == 1
    pred = json.loads(rec["metadata"]["prediction"])
    assert pred == [
        {"instrument": "grasper", "x1": 0.25, "y1": 0.25, "w": 0.5, "h": 0.5}
    ]


# ─── Media index helper ────────────────────────────────────────────────

class _FakeTask:
    def __init__(self, id_: str, data: dict) -> None:
        self.id = id_
        self.data = data


def test_build_task_media_index_picks_primary_image():
    t = _FakeTask("t1", {
        "media": [
            {"kind": "image", "role": "primary", "path": "frames/a.jpg"},
            {"kind": "image", "role": "interval_end", "path": "frames/b.jpg"},
        ],
    })
    idx = build_task_media_index([t])
    assert idx == {"t1": "frames/a.jpg"}


def test_build_task_media_index_skips_tasks_without_primary():
    t = _FakeTask("t1", {
        "media": [
            {"kind": "image", "role": "interval_start", "path": "frames/a.jpg"},
        ],
    })
    idx = build_task_media_index([t])
    assert idx == {}


# ─── Qwen2.5-VL pixel-resized path ─────────────────────────────────────

def test_pixel_resized_rewrite_divides_by_smart_resize_dims(tmp_path):
    # 854×480 (matches our cholect50 frames) → smart_resize (factor=28)
    # gives (resized_h, resized_w) = (476, 840). A full-frame box at
    # [0, 0, 840, 476] in Qwen2.5-VL output normalises to (0,0,1,1).
    img = _make_frame(tmp_path, "frame.jpg", w=854, h=480)
    rh, rw = smart_resize(480, 854, factor=28)
    assert (rh, rw) == (476, 840)

    rec = _qwen_record(
        "t_q25",
        [{"bbox_2d": [0, 0, rw, rh], "label": "grasper"}],
        convention=QWEN_PIXEL_RESIZED,
    )
    n = rewrite_predictions_for_qwen_grounding(
        [rec],
        task_media_index={"t_q25": str(img)},
    )
    assert n == 1
    pred = json.loads(rec["metadata"]["prediction"])
    assert pred == [
        {"instrument": "grasper", "x1": 0.0, "y1": 0.0, "w": 1.0, "h": 1.0}
    ]


def test_pixel_resized_rewrite_skips_without_image():
    # When ``task_media_index`` can't resolve the image, the pixel-resized
    # path cannot normalise safely — the record is left untouched rather
    # than silently dropped.
    rec = _qwen_record(
        "t_q25",
        [{"bbox_2d": [0, 0, 100, 100], "label": "grasper"}],
        convention=QWEN_PIXEL_RESIZED,
    )
    n = rewrite_predictions_for_qwen_grounding(
        [rec], task_media_index={"t_q25": "/does/not/exist.jpg"},
    )
    assert n == 0
    # Raw Qwen prediction preserved.
    assert "bbox_2d" in rec["metadata"]["prediction"]


def test_smart_resize_factor_32_for_qwen3vl():
    # Qwen3-VL uses patch_size=16, merge_size=2 → effective factor 32.
    # 854×480 snaps differently than Qwen2/2.5-VL's factor-28 pipeline.
    rh_28, rw_28 = smart_resize(480, 854, factor=28)
    rh_32, rw_32 = smart_resize(480, 854, factor=32)
    assert (rh_28, rw_28) == (476, 840)
    assert rh_32 % 32 == 0 and rw_32 % 32 == 0
    assert (rh_32, rw_32) == (480, 864)


def test_rewrite_skips_non_grounding_predictions_in_dataset_sweep():
    # In a dataset-wide sweep with ``--contract qwen_grounding``, records
    # for non-localisation tasks still carry the run-level bbox_convention
    # flag — but their predictions are DirectAnswer-style (strings / label
    # lists / rubric dicts). The eval rewriter must NOT overwrite those
    # with ``[]`` just because the flag says "qwen convention".
    records = [
        # Legit grounding prediction — should be rewritten
        _qwen_record(
            "loc-task",
            [{"bbox_2d": [0, 0, 1000, 1000], "label": "grasper"}],
        ),
        # phase_recognition — plain string, NOT grounding
        {
            "task_id": "phase-task",
            "metadata": {
                "prediction": "preparation",
                "ground_truth": "preparation",
                "agent_config": {
                    "bbox_convention": "qwen_normalized_1000",
                    "bbox_smart_resize_factor": 28,
                },
            },
        },
        # tool_detection — label list, NOT grounding
        {
            "task_id": "det-task",
            "metadata": {
                "prediction": '["grasper", "hook"]',
                "ground_truth": '["grasper", "hook"]',
                "agent_config": {
                    "bbox_convention": "qwen_normalized_1000",
                    "bbox_smart_resize_factor": 28,
                },
            },
        },
    ]
    n = rewrite_predictions_for_qwen_grounding(records)
    assert n == 1  # only the grounding record was rewritten

    # Grounding record: overwritten to normalised xywh shape.
    assert json.loads(records[0]["metadata"]["prediction"]) == [
        {"instrument": "grasper", "x1": 0.0, "y1": 0.0, "w": 1.0, "h": 1.0}
    ]
    # phase_recognition: untouched plain string.
    assert records[1]["metadata"]["prediction"] == "preparation"
    # tool_detection: untouched JSON list of labels.
    assert json.loads(records[2]["metadata"]["prediction"]) == ["grasper", "hook"]


def test_legacy_thinking_label_still_dispatched():
    # Earlier Thinking runs were stamped with the old ``qwen_pixel_resized``
    # label before we realised the coords were actually in the [0, 1000]
    # frame. Those artifacts must keep normalising via the /1000 path,
    # not the new pixel_resized path — otherwise eval on pre-fix JSONLs
    # would crash (no image_path) or silently score 0.
    rec = {
        "task_id": "legacy",
        "metadata": {
            "prediction": json.dumps(
                [{"bbox_2d": [0, 0, 500, 1000], "label": "grasper"}]
            ),
            "ground_truth": "[]",
            "agent_config": {
                # Original stamp used the eventually-renamed label.
                "bbox_convention": "qwen_pixel_resized_legacy_thinking",
            },
        },
    }
    # No image needed — legacy alias maps to /1000 path.
    n = rewrite_predictions_for_qwen_grounding([rec])
    assert n == 1
    pred = json.loads(rec["metadata"]["prediction"])
    assert pred == [
        {"instrument": "grasper", "x1": 0.0, "y1": 0.0, "w": 0.5, "h": 1.0}
    ]
