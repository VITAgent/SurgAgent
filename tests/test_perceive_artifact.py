"""Tests for the perceive artifact feature:

* overlay rendering (``draw_proposal_overlay`` + ``_find_mark_location``)
* env-side artifact registry / episode accumulation / reset
* ``obs["media"]`` and ``obs["artifacts"]`` injection in ``_augment_obs``
* ``ToolResult`` shape (artifact_id + annotated_image)
* overlay failure surfaces as ``ToolResult(success=False)``
* BatchRunner snapshot of ``_artifact_registry`` into episode metadata
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

import envs  # noqa: F401

import numpy as np
import pytest
import surgagent

from envs.surgagentgym.tools.perceive import (
    OVERLAY_PALETTE,
    _find_mark_location,
    draw_proposal_overlay,
)
from surgagent.toolbox.perception_backend import (
    ProposalBBox,
    ProposalCenter,
    RawPerception,
    RawProposal,
)


# ─── Fixtures ───────────────────────────────────────────────────────────

@pytest.fixture
def env():
    e = surgagent.make(
        "SurgAgentGym/SurgAgentGymEnv-v0",
        condition="C0",
        visual_config="V1",
    )
    yield e
    e.close()


def _sample_frame(tmp_path: Path, size: tuple[int, int] = (120, 80)) -> Path:
    from PIL import Image

    img = Image.new("RGB", size, (30, 30, 30))
    path = tmp_path / "frame.jpg"
    img.save(path, "JPEG")
    return path


def _proposal(
    pid: str,
    mask: np.ndarray,
    score: float = 0.9,
) -> RawProposal:
    ys, xs = np.where(mask)
    if xs.size == 0:
        x1, y1, w, h = 0.0, 0.0, 1.0, 1.0
    else:
        x1 = float(xs.min())
        y1 = float(ys.min())
        w = float(xs.max() - xs.min() + 1)
        h = float(ys.max() - ys.min() + 1)
    area = int(mask.sum())
    total = int(mask.shape[0] * mask.shape[1]) or 1
    return RawProposal(
        proposal_id=pid,
        score=score,
        bbox=ProposalBBox(x1=x1, y1=y1, w=w, h=h),
        mask_area=area,
        area_ratio=area / total,
        center=ProposalCenter(x=x1 + w / 2.0, y=y1 + h / 2.0),
        mask=mask,
    )


def _install_fake_perceive_backend(env, proposals: list[RawProposal], image_size: tuple[int, int]):
    """Replace the env's perception backend so tests don't need a real SAM."""
    width, height = image_size

    class _Backend:
        def infer(self, image_path):  # noqa: ARG002
            return RawPerception(
                proposals=list(proposals),
                image_width=width,
                image_height=height,
                backend_metadata={"backend": "fake", "model_id": "fake/model"},
            )

    env._visual_models_enabled = True
    env._perception_backend = _Backend()


def _reset_with_image(env, image_path: Path, task_id: str = "test-task-1"):
    task = {
        "id": task_id,
        "goal": "test goal",
        "answer": "answer",
        "media": [
            {"kind": "image", "role": "primary", "path": str(image_path)},
        ],
    }
    obs, _ = env.reset(options={"task": task})
    return obs, task


# ─── _find_mark_location ────────────────────────────────────────────────

def test_find_mark_location_returns_interior_point_for_concave_mask():
    """U-shaped mask: centroid would fall outside, distance transform must stay inside."""
    mask = np.zeros((40, 40), dtype=bool)
    mask[5:35, 5:15] = True   # left vertical bar
    mask[5:35, 25:35] = True  # right vertical bar
    mask[25:35, 5:35] = True  # bottom connector (U shape)

    x, y = _find_mark_location(mask)

    # Marker must land on a mask pixel (mark location is offset by (+2, -6),
    # so check a 3x3 window around the pre-offset origin).
    from envs.surgagentgym.tools.perceive import OVERLAY_MARK_TEXT_OFFSET
    base_x = x - OVERLAY_MARK_TEXT_OFFSET[0]
    base_y = y - OVERLAY_MARK_TEXT_OFFSET[1]
    assert 0 <= base_y < 40 and 0 <= base_x < 40
    assert mask[base_y, base_x]


def test_find_mark_location_empty_mask_returns_origin():
    mask = np.zeros((10, 10), dtype=bool)
    x, y = _find_mark_location(mask)
    assert (x, y) == (0, 0)


# ─── draw_proposal_overlay ──────────────────────────────────────────────

def test_draw_overlay_writes_jpg(tmp_path):
    frame = _sample_frame(tmp_path, size=(100, 60))
    mask = np.zeros((60, 100), dtype=bool)
    mask[20:40, 30:70] = True
    prop = _proposal("1", mask)
    out = tmp_path / "subdir" / "overlay.jpg"

    draw_proposal_overlay(str(frame), [prop], out)

    assert out.exists()
    from PIL import Image
    rendered = Image.open(out)
    assert rendered.size == (100, 60)


def test_draw_overlay_handles_multiple_proposals(tmp_path):
    frame = _sample_frame(tmp_path, size=(120, 80))
    # Two non-overlapping masks
    m1 = np.zeros((80, 120), dtype=bool)
    m1[10:40, 10:50] = True
    m2 = np.zeros((80, 120), dtype=bool)
    m2[40:70, 60:110] = True
    out = tmp_path / "overlay.jpg"

    draw_proposal_overlay(str(frame), [_proposal("1", m1), _proposal("2", m2)], out)

    assert out.exists()
    # Output must have distinct pixels from base (we drew something).
    from PIL import Image
    base = np.asarray(Image.open(frame))
    rendered = np.asarray(Image.open(out))
    assert not np.array_equal(base, rendered)


def test_draw_overlay_raises_on_missing_image(tmp_path):
    mask = np.zeros((30, 30), dtype=bool)
    mask[5:10, 5:10] = True
    prop = _proposal("1", mask)
    with pytest.raises(Exception):
        draw_proposal_overlay(str(tmp_path / "does_not_exist.jpg"), [prop], tmp_path / "out.jpg")


# ─── _run_perceive artifact production ──────────────────────────────────

def test_run_perceive_produces_artifact(env, tmp_path):
    frame = _sample_frame(tmp_path)
    mask = np.zeros((80, 120), dtype=bool)
    mask[15:45, 20:60] = True
    _install_fake_perceive_backend(env, [_proposal("1", mask)], image_size=(120, 80))
    env.perception_output_dir = tmp_path / "artifact_root"
    _reset_with_image(env, frame, task_id="unit-task-A")

    result = env._run_perceive(frame="current", granularity="fine")

    assert result.success is True
    assert result.output["artifact_id"] == "perceive-unit-task-A-step0"
    jpg_path = Path(result.output["annotated_image"])
    assert jpg_path.exists()
    assert str(jpg_path).endswith("step_0_fine.jpg")
    assert result.output["artifact_id"] in env._artifact_registry
    entry = env._artifact_registry[result.output["artifact_id"]]
    assert entry["kind"] == "perceive_overlay"
    assert entry["annotated_image"] == str(jpg_path)
    assert entry["n_proposals"] == 1


def test_run_perceive_accumulates_across_steps(env, tmp_path):
    frame = _sample_frame(tmp_path)
    mask = np.zeros((80, 120), dtype=bool)
    mask[15:40, 20:50] = True
    _install_fake_perceive_backend(env, [_proposal("1", mask)], image_size=(120, 80))
    env.perception_output_dir = tmp_path / "artifact_root"
    _reset_with_image(env, frame, task_id="unit-task-B")

    # env.step() increments _step_count *before* dispatching the tool,
    # so the tool sees _step_count = 1 during the first action and 2
    # during the second. _run_perceive converts this to 0-based step_idx
    # to match BatchRunner's StepRecord.step.
    env._step_count += 1
    env._run_perceive(frame="current", granularity="coarse")
    env._step_count += 1
    env._run_perceive(frame="current", granularity="fine")

    assert len(env._artifact_registry) == 2
    assert len(env._episode_artifacts) == 2
    assert len(env._accumulated_media) == 2
    ids = [e["artifact_id"] for e in env._episode_artifacts]
    assert ids == ["perceive-unit-task-B-step0", "perceive-unit-task-B-step1"]


def test_reset_clears_artifact_state(env, tmp_path):
    frame = _sample_frame(tmp_path)
    mask = np.zeros((80, 120), dtype=bool)
    mask[10:30, 20:50] = True
    _install_fake_perceive_backend(env, [_proposal("1", mask)], image_size=(120, 80))
    env.perception_output_dir = tmp_path / "artifact_root"

    _reset_with_image(env, frame, task_id="first-task")
    env._run_perceive(frame="current", granularity="fine")
    assert env._artifact_registry

    _reset_with_image(env, frame, task_id="second-task")
    assert env._artifact_registry == {}
    assert env._episode_artifacts == []
    assert env._accumulated_media == []
    assert env._perceive_call_history == []


def test_repeated_perceive_same_frame_granularity_is_rejected(env, tmp_path):
    frame = _sample_frame(tmp_path)
    mask = np.zeros((80, 120), dtype=bool)
    mask[10:30, 20:50] = True
    _install_fake_perceive_backend(env, [_proposal("1", mask)], image_size=(120, 80))
    _reset_with_image(env, frame, task_id="repeat-guard")

    first = env._run_perceive(frame="current", granularity="coarse")
    second = env._run_perceive(frame="current", granularity="coarse")

    assert first.success is True
    assert second.success is False
    assert "Repeated perceive call rejected" in second.error
    assert len(env._perceive_call_history) == 1


def test_single_image_perceive_budget_forces_submit_only(env, tmp_path):
    frame = _sample_frame(tmp_path)
    mask = np.zeros((80, 120), dtype=bool)
    mask[10:30, 20:50] = True
    _install_fake_perceive_backend(env, [_proposal("1", mask)], image_size=(120, 80))
    _reset_with_image(env, frame, task_id="single-budget")

    assert env._run_perceive(frame="current", granularity="coarse").success is True
    assert env._run_perceive(frame="current", granularity="fine").success is True
    blocked = env._run_perceive(frame=frame, granularity="coarse")

    assert blocked.success is False
    assert "perceive budget exhausted" in blocked.error
    obs = env._augment_obs({})
    assert {tool["name"] for tool in obs["available_tools"]} == {"submit"}
    assert obs["force_submit"]["perceive_budget_exhausted"] is True


def test_run_perceive_overlay_failure_returns_error(env, tmp_path, monkeypatch):
    frame = _sample_frame(tmp_path)
    mask = np.zeros((80, 120), dtype=bool)
    mask[10:30, 20:50] = True
    _install_fake_perceive_backend(env, [_proposal("1", mask)], image_size=(120, 80))
    env.perception_output_dir = tmp_path / "artifact_root"
    _reset_with_image(env, frame, task_id="unit-task-C")

    # Force overlay rendering to blow up.
    from envs.surgagentgym import env as env_module

    def _broken(*_args, **_kwargs):
        raise RuntimeError("synthetic overlay failure")

    monkeypatch.setattr(env_module, "draw_proposal_overlay", _broken)

    result = env._run_perceive(frame="current", granularity="fine")

    assert result.success is False
    assert "overlay" in result.error.lower()
    assert "synthetic overlay failure" in result.error
    # Registry stays empty — nothing was successfully produced.
    assert env._artifact_registry == {}
    assert env._episode_artifacts == []
    assert env._accumulated_media == []


# ─── obs["media"] / obs["artifacts"] injection ──────────────────────────

def test_augment_obs_injects_media_and_artifacts(env, tmp_path):
    frame = _sample_frame(tmp_path)
    mask = np.zeros((80, 120), dtype=bool)
    mask[15:45, 20:60] = True
    _install_fake_perceive_backend(env, [_proposal("1", mask)], image_size=(120, 80))
    env.perception_output_dir = tmp_path / "artifact_root"
    _reset_with_image(env, frame, task_id="unit-task-D")

    env._run_perceive(frame="current", granularity="fine")

    # Manually call _augment_obs with an empty base_obs to check injection.
    obs = env._augment_obs({})
    media = obs.get("media") or []
    roles = [item.get("role") for item in media]
    assert "primary" in roles  # original frame from task.media still present
    assert "perceive_overlay" in roles  # overlay was appended

    artifacts = obs.get("artifacts") or []
    assert len(artifacts) == 1
    assert artifacts[0]["kind"] == "perceive_overlay"
    assert artifacts[0]["artifact_id"].startswith("perceive-unit-task-D-step")


def test_accumulated_media_persists_across_turns(env, tmp_path):
    """After two perceive calls, obs["media"] must contain both overlays + the original."""
    frame = _sample_frame(tmp_path)
    mask1 = np.zeros((80, 120), dtype=bool)
    mask1[15:40, 20:50] = True
    mask2 = np.zeros((80, 120), dtype=bool)
    mask2[40:65, 55:100] = True
    _install_fake_perceive_backend(env, [_proposal("1", mask1)], image_size=(120, 80))
    env.perception_output_dir = tmp_path / "artifact_root"
    _reset_with_image(env, frame, task_id="unit-task-E")

    env._run_perceive(frame="current", granularity="coarse")
    env._step_count += 1
    # Swap backend's payload for the second call so the two overlays differ.
    _install_fake_perceive_backend(env, [_proposal("1", mask2)], image_size=(120, 80))
    env._run_perceive(frame="current", granularity="fine")

    obs = env._augment_obs({})
    media = obs.get("media") or []
    perceive_overlays = [m for m in media if m.get("role") == "perceive_overlay"]
    assert len(perceive_overlays) == 2  # accumulation, not drain
    artifacts = obs.get("artifacts") or []
    assert len(artifacts) == 2


# ─── BatchRunner snapshot into metadata ─────────────────────────────────

def test_batch_runner_snapshots_artifact_registry(env, tmp_path):
    """Exercise the runner-level snapshot hook without running a full model."""
    from surgagent.agents.base import AgentResponse
    from surgagent.core.schema import ActionCall, AgentStep
    from surgagent.runners.batch import BatchRunner

    frame = _sample_frame(tmp_path)
    mask = np.zeros((80, 120), dtype=bool)
    mask[15:40, 20:50] = True
    _install_fake_perceive_backend(env, [_proposal("1", mask)], image_size=(120, 80))
    env.perception_output_dir = tmp_path / "artifact_root"

    # Minimal stub agent: step 1 calls perceive, step 2 submits.
    class StubAgent:
        config = {"model": "stub"}
        total_usage: dict[str, int] = {}

        def __init__(self):
            self._calls = 0

        def reset(self):
            self._calls = 0

        def act(self, obs):  # noqa: ARG002
            self._calls += 1
            if self._calls == 1:
                call = ActionCall(
                    action="perceive",
                    params={"frame": "current", "granularity": "fine"},
                )
            else:
                call = ActionCall(action="submit", params={"answer": "done"})
            step = AgentStep(reasoning=None, action_call=call, raw="")
            return AgentResponse(
                step=step,
                raw_request=[],
                raw_response="",
                usage={},
                parsed_ok=True,
            )

    task = {
        "id": "batch-task-1",
        "goal": "g",
        "answer": "done",
        "media": [{"kind": "image", "role": "primary", "path": str(frame)}],
    }
    runner = BatchRunner(
        env=env,
        agent=StubAgent(),
        max_steps=3,
        verbose=False,
    )
    record = runner._run_one(task, idx=0)

    assert "artifact_registry" in record.metadata
    reg = record.metadata["artifact_registry"]
    assert any(k.startswith("perceive-batch-task-1-step") for k in reg)


# ─── Palette sanity ─────────────────────────────────────────────────────

def test_overlay_palette_avoids_red():
    """Surgical palette must not contain saturated red (blends with tissue)."""
    for r, g, b in OVERLAY_PALETTE:
        assert not (r >= 230 and g <= 30 and b <= 30), (r, g, b)


# ─── Run-level timestamp scoping ─────────────────────────────────────────

def test_batch_runner_scopes_artifact_dir_by_timestamp(env):
    """BatchRunner auto-assigns env.perception_output_dir = tmp/artifact/<YYYYMMDD>.

    Date granularity keeps a day's runs in a single folder; <task_id>
    subdirs are self-disambiguating so same-day reruns overwrite cleanly.
    """
    import re

    from surgagent.runners.batch import BatchRunner

    # Stub agent is irrelevant here; we just inspect what the runner sets up.
    class _NoopAgent:
        config: dict = {}
        total_usage: dict = {}

        def reset(self):
            pass

    # env.perception_output_dir is None by default → runner should auto-set
    assert env.perception_output_dir is None
    runner = BatchRunner(env=env, agent=_NoopAgent(), verbose=False)

    # Set
    assert env.perception_output_dir is not None
    p = Path(env.perception_output_dir)
    # tmp/artifact/<YYYYMMDD>
    assert p.parent.name == "artifact"
    assert p.parent.parent.name == "tmp"
    assert re.fullmatch(r"\d{8}", p.name), p.name
    # And runner exposes the timestamp for downstream tracing
    assert runner._run_timestamp == p.name


def test_batch_runner_honors_explicit_perception_output_dir(env, tmp_path):
    """If caller set env.perception_output_dir, runner does NOT override."""
    from surgagent.runners.batch import BatchRunner

    class _NoopAgent:
        config: dict = {}
        total_usage: dict = {}

        def reset(self):
            pass

    pre = tmp_path / "custom_root"
    env.perception_output_dir = pre
    BatchRunner(env=env, agent=_NoopAgent(), verbose=False)
    assert env.perception_output_dir == pre
