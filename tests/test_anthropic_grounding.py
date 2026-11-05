"""Tests for :class:`AnthropicGroundingContract` — Claude native grounding
path (pixel coords of the resized/padded image, per Anthropic's vision docs)."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from benchmarks.grounding_normalization import (
    CLAUDE_PIXEL_RESIZED,
    KNOWN_GROUNDING_CONVENTIONS,
    claude_resize_dims,
    rewrite_predictions_for_qwen_grounding,
)
from surgagent.agents.structured_output.anthropic_grounding import (
    AnthropicGroundingContract,
)
from surgagent.agents.structured_output.base import LLMResponse, ParsedText
from surgagent.core.schema import ActionParseError


def _response(content: str) -> LLMResponse:
    return LLMResponse(content=content)


# ─── claude_resize_dims — matches Anthropic docs ───────────────────────

def test_claude_resize_no_rescale_when_within_limit():
    # 854x480 (cholect50) has long edge 854, well under 1568 → no scaling,
    # just 28-multiple padding on bottom/right.
    rh, rw, ph, pw = claude_resize_dims(480, 854)
    assert (rh, rw) == (480, 854)
    # Pad to next multiple of 28: 480→504 (18*28), 854→868 (31*28)
    assert (ph, pw) == (504, 868)


def test_claude_resize_downscales_when_over_limit():
    # 4000×3000 is 4000 long edge > 1568 → scale = 1568/4000 = 0.392
    rh, rw, ph, pw = claude_resize_dims(3000, 4000, max_long_edge=1568)
    assert rw == 1568
    assert rh == round(3000 * 1568 / 4000)  # ≈ 1176
    # Padded to 28 multiples
    assert pw % 28 == 0 and pw >= rw
    assert ph % 28 == 0 and ph >= rh


def test_claude_resize_opus_47_larger_limit():
    # Opus 4.7 allows 2576 px long edge — cholect50 856×480 still unchanged,
    # but a 3000-edge image scales differently.
    rh, rw, _, _ = claude_resize_dims(3000, 4000, max_long_edge=2576)
    assert rw == 2576


# ─── Contract basic markers ────────────────────────────────────────────

def test_contract_coord_convention():
    assert AnthropicGroundingContract.COORD_CONVENTION == CLAUDE_PIXEL_RESIZED
    assert CLAUDE_PIXEL_RESIZED in KNOWN_GROUNDING_CONVENTIONS
    assert AnthropicGroundingContract.TEMPLATE_SUFFIX == "claude"
    assert AnthropicGroundingContract.CLAUDE_MAX_LONG_EDGE == 1568


def test_contract_no_guided_decoding():
    c = AnthropicGroundingContract()
    assert c.request_kwargs([]) == {}


def test_contract_leaves_system_prompt_empty_on_grounding():
    c = AnthropicGroundingContract()
    assert c.system_prompt_suffix([]) == ""


# ─── Contract parse ────────────────────────────────────────────────────

def test_contract_parses_plain_json():
    c = AnthropicGroundingContract()
    r = c.parse(_response(
        '[{"bbox_2d": [100, 50, 300, 250], "label": "grasper"}]'
    ))
    assert isinstance(r, ParsedText)
    assert json.loads(r.text) == [
        {"bbox_2d": [100, 50, 300, 250], "label": "grasper"}
    ]


def test_contract_parses_single_object_wrapped_as_list():
    # Claude occasionally returns a single object when asked for a list.
    c = AnthropicGroundingContract()
    r = c.parse(_response(
        '{"bbox_2d": [10, 20, 30, 40], "label": "hook"}'
    ))
    assert isinstance(r, ParsedText)
    assert json.loads(r.text) == [
        {"bbox_2d": [10, 20, 30, 40], "label": "hook"}
    ]


def test_contract_strips_json_code_fence():
    c = AnthropicGroundingContract()
    r = c.parse(_response(
        "```json\n"
        '[{"bbox_2d": [0, 0, 100, 100], "label": "scissors"}]\n'
        "```"
    ))
    assert isinstance(r, ParsedText)
    assert json.loads(r.text) == [
        {"bbox_2d": [0, 0, 100, 100], "label": "scissors"}
    ]


def test_contract_extracts_json_from_surrounding_prose():
    c = AnthropicGroundingContract()
    r = c.parse(_response(
        "The visible instrument is a grasper. Here is the bounding box:\n"
        '[{"bbox_2d": [500, 300, 700, 450], "label": "grasper"}]'
    ))
    assert isinstance(r, ParsedText)
    assert json.loads(r.text) == [
        {"bbox_2d": [500, 300, 700, 450], "label": "grasper"}
    ]


def test_contract_rejects_unparseable():
    c = AnthropicGroundingContract()
    r = c.parse(_response("I'm sorry, I can't detect objects in images."))
    assert isinstance(r, ActionParseError)


# ─── Goal swap via set_runtime_context ─────────────────────────────────

def test_contract_rewrites_goal_for_grounding_task(tmp_path):
    (tmp_path / "cholect50" / "templates").mkdir(parents=True)
    (tmp_path / "cholect50" / "labels").mkdir(parents=True)
    (tmp_path / "cholect50" / "templates" / "tool_localization_claude.txt").write_text(
        "Locate the instrument in {surgery_type}. Labels:\n{labels}\nOutput JSON.",
        encoding="utf-8",
    )
    (tmp_path / "cholect50" / "labels" / "tool_localization.txt").write_text(
        "grasper\nhook\n", encoding="utf-8",
    )

    c = AnthropicGroundingContract()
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


def test_contract_fallback_on_non_grounding_task():
    # phase_recognition / tool_detection / etc. flow through the
    # AnthropicDirectAnswerContract fallback — goal is NOT rewritten and
    # parse is delegated (does NOT go through Claude's grounding JSON path).
    c = AnthropicGroundingContract()
    obs = {
        "goal": "ORIGINAL template for phase_recognition",
        "metadata": {
            "dataset": "cholect50",
            "task": "phase_recognition",
            "surgery_type": "laparoscopic cholecystectomy",
        },
    }
    c.set_runtime_context(obs)

    # Goal NOT swapped to Claude grounding prompt.
    assert obs["goal"] == "ORIGINAL template for phase_recognition"

    # Grounding-mode check flips correctly.
    assert c._is_grounding_task() is False

    # request_kwargs delegates to fallback (so Anthropic tool_use schema
    # is emitted for non-grounding tasks as normal).
    kwargs = c.request_kwargs([])
    assert "tools" in kwargs, "fallback should request Anthropic tool_use schema"


# ─── End-to-end normalizer via rewrite_predictions_for_qwen_grounding ─

def _make_frame(tmp_path, name, w, h):
    p = tmp_path / name
    Image.new("RGB", (w, h), color=(128, 128, 128)).save(p, format="JPEG")
    return p


def test_rewrite_normalizes_claude_prediction_with_resize_pad(tmp_path):
    # 854×480 cholect50-style image: no downscale, only padding.
    # resized = (480, 854), padded = (504, 868).
    # Normalize by RESIZED (image content region), not padded.
    img = _make_frame(tmp_path, "frame.jpg", w=854, h=480)
    # Claude outputs a box in the padded canvas. Box at (854, 480) is
    # the bottom-right of the image content.
    record = {
        "task_id": "claude-task",
        "metadata": {
            "prediction": json.dumps([
                {"bbox_2d": [0, 0, 854, 480], "label": "grasper"}
            ]),
            "ground_truth": "[]",
            "agent_config": {
                "bbox_convention": CLAUDE_PIXEL_RESIZED,
                "bbox_smart_resize_factor": 28,
            },
        },
    }
    n = rewrite_predictions_for_qwen_grounding(
        [record], task_media_index={"claude-task": str(img)},
    )
    assert n == 1
    pred = json.loads(record["metadata"]["prediction"])
    # Full-image box normalised to (0, 0, 1, 1)
    assert pred == [
        {"instrument": "grasper", "x1": 0.0, "y1": 0.0, "w": 1.0, "h": 1.0}
    ]


def test_rewrite_handles_partial_box_with_claude_convention(tmp_path):
    img = _make_frame(tmp_path, "frame.jpg", w=854, h=480)
    # Box at (214, 120, 641, 360) in resized pixels — centered quarter.
    record = {
        "task_id": "claude-task",
        "metadata": {
            "prediction": json.dumps([
                {"bbox_2d": [214, 120, 641, 360], "label": "grasper"},
            ]),
            "ground_truth": "[]",
            "agent_config": {
                "bbox_convention": CLAUDE_PIXEL_RESIZED,
                "bbox_smart_resize_factor": 28,
            },
        },
    }
    rewrite_predictions_for_qwen_grounding(
        [record], task_media_index={"claude-task": str(img)},
    )
    pred = json.loads(record["metadata"]["prediction"])
    box = pred[0]
    # 214/854 ≈ 0.25, 120/480 = 0.25, width = (641-214)/854 ≈ 0.5, height = (360-120)/480 = 0.5
    assert box["x1"] == pytest.approx(214 / 854, abs=1e-4)
    assert box["y1"] == pytest.approx(120 / 480, abs=1e-4)
    assert box["w"] == pytest.approx((641 - 214) / 854, abs=1e-4)
    assert box["h"] == pytest.approx((360 - 120) / 480, abs=1e-4)
    assert box["instrument"] == "grasper"


def test_rewrite_skips_claude_record_without_image(tmp_path):
    record = {
        "task_id": "claude-task",
        "metadata": {
            "prediction": json.dumps([
                {"bbox_2d": [10, 20, 30, 40], "label": "grasper"}
            ]),
            "ground_truth": "[]",
            "agent_config": {
                "bbox_convention": CLAUDE_PIXEL_RESIZED,
            },
        },
    }
    n = rewrite_predictions_for_qwen_grounding(
        [record], task_media_index={"claude-task": "/does/not/exist.jpg"},
    )
    assert n == 0
    # Raw Claude prediction preserved.
    assert "bbox_2d" in record["metadata"]["prediction"]
