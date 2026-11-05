"""Tests for multi-frame perceive support (issue #96).

Covers:
* task-aware schema: multi-frame tasks expose an integer `frame` field
  aligned to the agent visual window (0..max_frames-1); single-image tasks
  see no `frame` field (prompt parity with the existing C1 pipeline).
* `_resolve_image_path` int-index branch: maps visual-window index to a
  concrete interval-role media item by uniform sampling.
* `_run_perceive` default: multi-frame tasks without an explicit index
  default to `max_frames // 2` (the middle frame of the visual window).
* Artifact filename: multi-frame calls get `_f{idx}` suffix; single-image
  calls keep the unsuffixed filename.
* Output metadata: multi-frame results include `frame_used` and
  `frame_total`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import envs  # noqa: F401

import numpy as np
import pytest
import surgagent

from surgagent.toolbox.perception_backend import (
    ProposalBBox,
    ProposalCenter,
    RawPerception,
    RawProposal,
)


# ─── Fixtures ───────────────────────────────────────────────────────────

@pytest.fixture
def env_multi_8():
    """Env with max_frames=8 (agent visual window size)."""
    e = surgagent.make(
        "SurgAgentGym/SurgAgentGymEnv-v0",
        condition="C1",
        visual_config="V1",
        max_frames=8,
    )
    yield e
    e.close()


@pytest.fixture
def env_no_max():
    """Env without max_frames (falls back to media-layer count)."""
    e = surgagent.make(
        "SurgAgentGym/SurgAgentGymEnv-v0",
        condition="C1",
        visual_config="V1",
    )
    yield e
    e.close()


def _sample_frame(tmp_path: Path, name: str = "frame.jpg", size=(120, 80)) -> Path:
    from PIL import Image

    img = Image.new("RGB", size, (30, 30, 30))
    path = tmp_path / name
    img.save(path, "JPEG")
    return path


def _proposal(pid: str, mask: np.ndarray, score: float = 0.9) -> RawProposal:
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


def _install_fake_backend(env, image_size=(120, 80)):
    width, height = image_size
    mask = np.zeros((height, width), dtype=bool)
    mask[15:45, 20:60] = True

    class _Backend:
        def __init__(self):
            self.last_image_path = None

        def infer(self, image_path):
            self.last_image_path = image_path
            return RawPerception(
                proposals=[_proposal("1", mask)],
                image_width=width,
                image_height=height,
                backend_metadata={"backend": "fake", "model_id": "fake/model"},
            )

    backend = _Backend()
    env._visual_models_enabled = True
    env._perception_backend = backend
    return backend


def _make_multiframe_task(tmp_path: Path, n_frames: int, task_id: str = "mf-task"):
    """Build a task dict whose media has `n_frames` 1fps interval frames."""
    media = []
    for i in range(n_frames):
        p = _sample_frame(tmp_path, name=f"f_{i:02d}.jpg")
        # Mirror ``expand_interval_media``: first expanded second is tagged
        # ``primary`` (no separate ``interval_start`` entry). Later seconds
        # carry ``interval_*`` roles. Previously this fixture emitted BOTH
        # ``primary`` and ``interval_start`` for i==0, which shifted every
        # index by one and made the sampling-math assertions only work by
        # coincidence.
        if i == 0:
            media.append({"kind": "image", "role": "primary", "path": str(p)})
        elif i == n_frames - 1:
            media.append({"kind": "image", "role": "interval_end", "path": str(p)})
        elif i == n_frames // 2:
            media.append({"kind": "image", "role": "interval_mid", "path": str(p)})
        else:
            media.append({"kind": "image", "role": "interval_support", "path": str(p)})
    return {
        "id": task_id,
        "goal": "multi-frame test",
        "answer": "ok",
        "media": media,
    }


def _make_singleimage_task(tmp_path: Path, task_id: str = "si-task"):
    p = _sample_frame(tmp_path, name="single.jpg")
    return {
        "id": task_id,
        "goal": "single-image test",
        "answer": "ok",
        "media": [{"kind": "image", "role": "primary", "path": str(p)}],
    }


# ─── Schema rendering ───────────────────────────────────────────────────

def test_multiframe_schema_exposes_frame_int(env_multi_8, tmp_path):
    task = _make_multiframe_task(tmp_path, n_frames=30, task_id="sch-mf")
    env_multi_8.reset(options={"task": task})

    schema = env_multi_8.toolbox.get_schema("perceive")
    assert schema is not None
    override = schema.params_schema_override

    assert override is not None, "multi-frame task must render params override"
    assert "frame" in override["properties"]
    frame_spec = override["properties"]["frame"]
    assert frame_spec["type"] == "integer"
    assert frame_spec["minimum"] == 0
    # max_frames=8 → max index = 7
    assert frame_spec["maximum"] == 7
    assert frame_spec["default"] == 4  # 8 // 2


def test_singleimage_schema_omits_frame(env_multi_8, tmp_path):
    task = _make_singleimage_task(tmp_path, task_id="sch-si")
    env_multi_8.reset(options={"task": task})

    schema = env_multi_8.toolbox.get_schema("perceive")
    assert schema is not None
    # Single-image: no schema override, falls back to legacy parameters list.
    assert schema.params_schema_override is None


# ─── Frame index → media mapping ────────────────────────────────────────

def test_frame_index_maps_to_media(env_multi_8, tmp_path):
    # 30 media items total (primary_0, interval_support_1..14, interval_mid_15,
    # interval_support_16..28, interval_end_29); `_interval_frames` returns all
    # 30 with the leading primary prepended (n_media == 30). Visual window = 8,
    # frame=3 → media_idx = round(3 * 29 / 7) = round(12.43) = 12, and
    # interval_frames[12].path == f_12.jpg.
    task = _make_multiframe_task(tmp_path, n_frames=30, task_id="map-mf")
    env_multi_8.reset(options={"task": task})
    backend = _install_fake_backend(env_multi_8)

    env_multi_8._run_perceive(frame=3, granularity="coarse")

    assert backend.last_image_path is not None
    assert "f_12.jpg" in backend.last_image_path


def test_frame_default_is_middle(env_multi_8, tmp_path):
    task = _make_multiframe_task(tmp_path, n_frames=30, task_id="def-mf")
    env_multi_8.reset(options={"task": task})
    backend = _install_fake_backend(env_multi_8)

    # No explicit frame → default max_frames//2 = 4 → media_idx =
    # round(4 * 29 / 7) = round(16.57) = 17
    env_multi_8._run_perceive(granularity="coarse")

    assert backend.last_image_path is not None
    assert "f_17.jpg" in backend.last_image_path


def test_frame_out_of_range_clamps(env_multi_8, tmp_path):
    task = _make_multiframe_task(tmp_path, n_frames=30, task_id="clamp-mf")
    env_multi_8.reset(options={"task": task})
    backend = _install_fake_backend(env_multi_8)

    # frame=999, visual=8, media=30 → idx = round(999 * 29 / 7) huge →
    # clamp to 29 → f_29.jpg.
    env_multi_8._run_perceive(frame=999, granularity="coarse")

    assert backend.last_image_path is not None
    assert "f_29.jpg" in backend.last_image_path


def test_max_frames_none_falls_back_to_media_size(env_no_max, tmp_path):
    # With max_frames=None, visual == media count → frame=k picks
    # interval_frames[k] directly.
    task = _make_multiframe_task(tmp_path, n_frames=10, task_id="fallback-mf")
    env_no_max.reset(options={"task": task})
    backend = _install_fake_backend(env_no_max)

    env_no_max._run_perceive(frame=5, granularity="coarse")

    assert backend.last_image_path is not None
    assert "f_05.jpg" in backend.last_image_path


# ─── Artifact filename ─────────────────────────────────────────────────

def test_artifact_filename_includes_frame(env_multi_8, tmp_path):
    task = _make_multiframe_task(tmp_path, n_frames=30, task_id="fname-mf")
    env_multi_8.reset(options={"task": task})
    _install_fake_backend(env_multi_8)
    env_multi_8.perception_output_dir = tmp_path / "artifact_root"

    result = env_multi_8._run_perceive(frame=3, granularity="coarse")

    assert result.success is True
    annotated = result.output.get("annotated_image")
    assert annotated is not None
    assert annotated.endswith("step_0_coarse_f3.jpg")


def test_singleimage_artifact_filename_unchanged(env_multi_8, tmp_path):
    task = _make_singleimage_task(tmp_path, task_id="fname-si")
    env_multi_8.reset(options={"task": task})
    _install_fake_backend(env_multi_8)
    env_multi_8.perception_output_dir = tmp_path / "artifact_root"

    result = env_multi_8._run_perceive(frame="current", granularity="coarse")

    assert result.success is True
    annotated = result.output.get("annotated_image")
    assert annotated is not None
    assert annotated.endswith("step_0_coarse.jpg"), (
        f"single-image filename regressed: {annotated}"
    )


# ─── Output metadata ───────────────────────────────────────────────────

def test_tool_result_reports_frame_used_and_total(env_multi_8, tmp_path):
    task = _make_multiframe_task(tmp_path, n_frames=30, task_id="meta-mf")
    env_multi_8.reset(options={"task": task})
    _install_fake_backend(env_multi_8)

    result = env_multi_8._run_perceive(frame=2, granularity="coarse")

    assert result.output.get("frame_used") == 2
    assert result.output.get("frame_total") == 8


def test_multiframe_perceive_budget_is_three_calls(env_multi_8, tmp_path):
    task = _make_multiframe_task(tmp_path, n_frames=30, task_id="budget-mf")
    env_multi_8.reset(options={"task": task})
    _install_fake_backend(env_multi_8)

    assert env_multi_8._run_perceive(frame=0, granularity="coarse").success is True
    assert env_multi_8._run_perceive(frame=4, granularity="coarse").success is True
    assert env_multi_8._run_perceive(frame=7, granularity="coarse").success is True
    blocked = env_multi_8._run_perceive(frame=1, granularity="coarse")

    assert blocked.success is False
    assert "perceive budget exhausted" in blocked.error
    obs = env_multi_8._augment_obs({})
    assert {tool["name"] for tool in obs["available_tools"]} == {"submit"}
    assert obs["force_submit"]["perceive_budget_exhausted"] is True


def test_singleimage_output_has_no_frame_metadata(env_multi_8, tmp_path):
    task = _make_singleimage_task(tmp_path, task_id="meta-si")
    env_multi_8.reset(options={"task": task})
    _install_fake_backend(env_multi_8)

    result = env_multi_8._run_perceive(frame="current", granularity="coarse")

    assert "frame_used" not in result.output
    assert "frame_total" not in result.output
