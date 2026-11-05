"""Regression tests for per-model perceive bbox conventions.

Verifies two layers of the wiring:

1. ``RawProposal.to_public_dict`` dispatches correctly for all four
   conventions and preserves numeric invariants (xyxy ordering, range).
2. ``BatchRunner`` reads ``PERCEIVE_BBOX_CONVENTION`` / ``SMART_RESIZE_FACTOR``
   / ``CLAUDE_MAX_LONG_EDGE`` off the agent's contract and pushes them
   onto the env.

This is the contract-driven path the grounding contracts rely on so each
model sees perceive proposals in its native coord frame.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from surgagent.toolbox.perception_backend import (
    PERCEIVE_CONVENTION_CLAUDE_PIXEL_RESIZED,
    PERCEIVE_CONVENTION_NORMALIZED_01,
    PERCEIVE_CONVENTION_NORMALIZED_1000,
    PERCEIVE_CONVENTION_QWEN_PIXEL_RESIZED,
    ProposalBBox,
    ProposalCenter,
    RawProposal,
)


# Representative cholect50 frame (854×480) with a small central-ish proposal.
IMG_W, IMG_H = 854, 480
_SAMPLE = RawProposal(
    proposal_id="p1",
    score=0.92,
    bbox=ProposalBBox(x1=550.0, y1=135.0, w=60.0, h=110.0),
    mask_area=4200,
    area_ratio=0.016,
    center=ProposalCenter(x=580, y=190),
)


def test_normalized_01_keeps_legacy_xywh_shape():
    d = _SAMPLE.to_public_dict(
        image_width=IMG_W, image_height=IMG_H,
        convention=PERCEIVE_CONVENTION_NORMALIZED_01,
    )
    # Legacy shape: dict-typed bbox with x1/y1/w/h, center with x/y, no
    # bbox_convention tag (to keep pre-patch prompts byte-identical).
    assert set(d["bbox"].keys()) == {"x1", "y1", "w", "h"}
    assert set(d["center"].keys()) == {"x", "y"}
    assert "bbox_convention" not in d
    assert "bbox_2d" not in d
    # Numeric sanity: all in [0, 1].
    for v in (*d["bbox"].values(), *d["center"].values()):
        assert 0.0 <= v <= 1.0


def test_normalized_1000_emits_xyxy_int_and_tag():
    d = _SAMPLE.to_public_dict(
        image_width=IMG_W, image_height=IMG_H,
        convention=PERCEIVE_CONVENTION_NORMALIZED_1000,
    )
    assert d["bbox_convention"] == PERCEIVE_CONVENTION_NORMALIZED_1000
    bbox2 = d["bbox_2d"]
    assert len(bbox2) == 4 and all(isinstance(v, int) for v in bbox2)
    x1, y1, x2, y2 = bbox2
    assert 0 <= x1 < x2 <= 1000
    assert 0 <= y1 < y2 <= 1000
    # 550/854 * 1000 ≈ 644; 610/854 * 1000 ≈ 714.
    assert bbox2 == [644, 281, 714, 510]
    assert d["center"] == [679, 396]


def test_qwen_pixel_resized_uses_smart_resize_28():
    d = _SAMPLE.to_public_dict(
        image_width=IMG_W, image_height=IMG_H,
        convention=PERCEIVE_CONVENTION_QWEN_PIXEL_RESIZED,
        smart_resize_factor=28,
    )
    assert d["bbox_convention"] == PERCEIVE_CONVENTION_QWEN_PIXEL_RESIZED
    # smart_resize(480, 854, factor=28) → (476, 840).
    # 550/854 * 840 = 540.88 → 541; 610/854 * 840 = 599.88 → 600.
    # 135/480 * 476 = 133.87 → 134; 245/480 * 476 = 242.79 → 243.
    assert d["bbox_2d"] == [541, 134, 600, 243]


def test_claude_pixel_resized_no_scale_for_small_image():
    d = _SAMPLE.to_public_dict(
        image_width=IMG_W, image_height=IMG_H,
        convention=PERCEIVE_CONVENTION_CLAUDE_PIXEL_RESIZED,
        claude_max_long_edge=1568,
    )
    assert d["bbox_convention"] == PERCEIVE_CONVENTION_CLAUDE_PIXEL_RESIZED
    # 854 ≤ 1568 → no scaling → pixels match the source image.
    assert d["bbox_2d"] == [550, 135, 610, 245]
    assert d["center"] == [580, 190]


def test_claude_pixel_resized_scales_for_large_image():
    # 1920×1080 image: longer edge 1920 > 1568 → scale = 1568/1920.
    # 1080 * (1568/1920) = 882. New frame: 882×1568.
    p = RawProposal(
        proposal_id="p1", score=0.5,
        bbox=ProposalBBox(x1=960.0, y1=540.0, w=100.0, h=200.0),
        mask_area=20000, area_ratio=0.01,
        center=ProposalCenter(x=1010, y=640),
    )
    d = p.to_public_dict(
        image_width=1920, image_height=1080,
        convention=PERCEIVE_CONVENTION_CLAUDE_PIXEL_RESIZED,
    )
    # 960/1920 * 1568 = 784; 1060/1920 * 1568 = 865.
    # 540/1080 * 882 = 441; 740/1080 * 882 = 604.
    assert d["bbox_2d"] == [784, 441, 866, 604]


def test_unknown_convention_raises():
    with pytest.raises(ValueError, match="Unknown perceive bbox convention"):
        _SAMPLE.to_public_dict(
            image_width=IMG_W, image_height=IMG_H, convention="bogus",
        )


def test_missing_dims_falls_back_to_legacy_pixels():
    d = _SAMPLE.to_public_dict(
        image_width=None, image_height=None,
        convention=PERCEIVE_CONVENTION_NORMALIZED_1000,  # ignored
    )
    # Defensive path: raw pixels in the legacy {x1,y1,w,h} dict shape.
    assert "bbox" in d and set(d["bbox"].keys()) == {"x1", "y1", "w", "h"}
    assert d["bbox"]["x1"] == 550.0


# ---------------------------------------------------------------------------
# BatchRunner plumbing — contract → env attrs
# ---------------------------------------------------------------------------


class _FakeContract:
    """Minimal contract stub: exposes the class attrs BatchRunner reads."""
    PERCEIVE_BBOX_CONVENTION = PERCEIVE_CONVENTION_QWEN_PIXEL_RESIZED
    SMART_RESIZE_FACTOR = 28
    # No CLAUDE_MAX_LONG_EDGE — verifies the missing-attr path.


class _FakeContractClaude:
    PERCEIVE_BBOX_CONVENTION = PERCEIVE_CONVENTION_CLAUDE_PIXEL_RESIZED
    CLAUDE_MAX_LONG_EDGE = 1568
    SMART_RESIZE_FACTOR = 28


class _FakeEnv:
    """Minimal env stub with exactly the attrs BatchRunner touches."""

    def __init__(self):
        self.perception_output_dir = None
        self.perceive_bbox_convention = "normalized_01"
        self.perceive_smart_resize_factor = 28
        self.perceive_claude_max_long_edge = 1568


def _build_runner_with(contract, env=None, model="test-model"):
    from surgagent.runners.batch import BatchRunner
    env = env or _FakeEnv()
    agent = MagicMock()
    agent._contract = contract
    agent.config = {"model": model}
    agent.total_cost = {}
    runner = BatchRunner(env=env, agent=agent, max_steps=5, verbose=False)
    return runner, env


def test_runner_propagates_qwen_contract_convention():
    _, env = _build_runner_with(_FakeContract())
    assert env.perceive_bbox_convention == PERCEIVE_CONVENTION_QWEN_PIXEL_RESIZED
    assert env.perceive_smart_resize_factor == 28
    # claude-specific knob untouched because contract doesn't expose it.
    assert env.perceive_claude_max_long_edge == 1568


def test_runner_propagates_claude_contract_convention():
    _, env = _build_runner_with(_FakeContractClaude())
    assert env.perceive_bbox_convention == PERCEIVE_CONVENTION_CLAUDE_PIXEL_RESIZED
    assert env.perceive_claude_max_long_edge == 1568


def test_runner_no_contract_keeps_env_defaults():
    # Agent without _contract attribute → env stays on normalized_01.
    from surgagent.runners.batch import BatchRunner
    env = _FakeEnv()
    agent = SimpleNamespace(config={"model": "gpt-4o"}, total_cost={}, reset=lambda: None)
    BatchRunner(env=env, agent=agent, max_steps=5, verbose=False)
    assert env.perceive_bbox_convention == "normalized_01"


def test_grounding_contracts_expose_correct_convention_attrs():
    """Each shipped grounding contract advertises its native perceive frame."""
    from surgagent.agents.structured_output.anthropic_grounding import (
        AnthropicGroundingContract,
    )
    from surgagent.agents.structured_output.internvl_grounding import (
        InternVLGroundingContract,
    )
    from surgagent.agents.structured_output.qwen_grounding import (
        Qwen25VLGroundingContract,
        QwenGroundingContract,
    )

    assert QwenGroundingContract.PERCEIVE_BBOX_CONVENTION == "normalized_1000"
    assert Qwen25VLGroundingContract.PERCEIVE_BBOX_CONVENTION == "qwen_pixel_resized"
    assert InternVLGroundingContract.PERCEIVE_BBOX_CONVENTION == "normalized_1000"
    assert AnthropicGroundingContract.PERCEIVE_BBOX_CONVENTION == "claude_pixel_resized"
