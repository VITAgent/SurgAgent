"""Tests for the core environment API and SurgAgentGymEnv."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import envs  # noqa: F401

import pytest
import surgagent

from envs.surgagentgym.tools.perceive import filter_proposals
from surgagent.benchmark.base import TaskInstance
from surgagent.toolbox.perception_backend import (
    ProposalBBox,
    ProposalCenter,
    RawPerception,
    RawProposal,
)


@pytest.fixture
def env():
    e = surgagent.make("SurgAgentGym/SurgAgentGymEnv-v0")
    yield e
    e.close()


@pytest.fixture
def no_tool_env():
    e = surgagent.make("SurgAgentGym/SurgAgentGymNoToolEnv-v0")
    yield e
    e.close()


def _raw_proposal(
    proposal_id: str,
    *,
    score: float,
    area_ratio: float,
    center_x: float,
    center_y: float,
) -> RawProposal:
    mask_area = int(area_ratio * 1_000_000)
    side = max(1.0, float(mask_area) ** 0.5)
    x1 = max(0.0, center_x - (side / 2.0))
    y1 = max(0.0, center_y - (side / 2.0))
    return RawProposal(
        proposal_id=proposal_id,
        score=score,
        bbox=ProposalBBox(x1=x1, y1=y1, w=side, h=side),
        mask_area=mask_area,
        area_ratio=area_ratio,
        center=ProposalCenter(x=center_x, y=center_y),
    )


def _bbox_proposal(
    proposal_id: str,
    *,
    score: float,
    area_ratio: float,
    x1: float,
    y1: float,
    w: float,
    h: float,
) -> RawProposal:
    return RawProposal(
        proposal_id=proposal_id,
        score=score,
        bbox=ProposalBBox(x1=x1, y1=y1, w=w, h=h),
        mask_area=int(area_ratio * 1_000_000),
        area_ratio=area_ratio,
        center=ProposalCenter(x=x1 + (w / 2.0), y=y1 + (h / 2.0)),
    )


def test_c0_no_kb_tools():
    c0_env = surgagent.make(
        "SurgAgentGym/SurgAgentGymEnv-v0",
        condition="C0",
        visual_config="V1",
    )
    try:
        obs, _ = c0_env.reset()
        tool_names = {tool["name"] for tool in obs["available_tools"]}
        assert {"perceive", "submit"}.issubset(tool_names)
        assert "lookup" not in tool_names
        system_config = obs["system_config"]
        assert set(system_config.keys()) == {"condition", "visual_config", "tools"}
        assert system_config["condition"] == "C0"
        assert system_config["visual_config"] == "V1"
        assert set(system_config["tools"]) == {"perceive", "submit"}
        assert "condition_config_path" not in system_config
        assert "visual_config_path" not in system_config
        assert c0_env.env_config.condition == "C0"
        assert c0_env.env_config.visual_config == "V1"
        assert c0_env.env_config.toolbox.tools == ["perceive"]
        assert c0_env.env_config.kb.enabled is False
        assert c0_env.env_config.reward.type == "binary"
    finally:
        c0_env.close()


def test_web_search_registers_only_when_enabled(monkeypatch):
    """web_search is registry-gated (issue #144): registered iff the toolbox
    flag is on, mirroring how retrieve is gated by kb.enabled."""
    monkeypatch.setenv("SERPER_API_KEY", "test-key-not-used")
    env = surgagent.make(
        "SurgAgentGym/SurgAgentGymEnv-v0", condition="C0", visual_config="V1"
    )
    try:
        env.env_config.toolbox.enable_web_search = True
        assert "web_search" in env._build_toolbox()._tools
        assert "web_search" in env._resolved_tool_names()

        env.env_config.toolbox.enable_web_search = False
        assert "web_search" not in env._build_toolbox()._tools
        assert "web_search" not in env._resolved_tool_names()
    finally:
        env.close()


def test_record_web_media_forwards_figures_not_screenshots(tmp_path, monkeypatch):
    """web_search figures reach the agent via obs["media"] (issue #144); page
    screenshots and unreachable refs are NOT forwarded.

    Figures go to WEB_FIGURE_DIR, not the perceive artifact dir: the run scripts
    point perceive at node-local /tmp, which is wiped at job end, and a fetched
    figure has no way to be regenerated.
    """
    from envs.surgagentgym.tools.web_extract import ExtractedImage, ExtractedPage

    monkeypatch.setenv("WEB_FIGURE_DIR", str(tmp_path))
    env = surgagent.make(
        "SurgAgentGym/SurgAgentGymEnv-v0", condition="C0", visual_config="V1"
    )
    try:
        env.perception_output_dir = tmp_path / "perceive-should-not-be-used"
        env._current_task = {"id": "task-1"}
        env._accumulated_media.clear()

        page = ExtractedPage(
            url="http://x/a", title="A", text="...",
            images=[
                ExtractedImage(caption="Fig 1", url="http://x/f1.png",
                               data=b"\x89PNG" + b"y" * 9000, content_type="image/png",
                               kind="figure"),
                ExtractedImage(caption="screenshot", url="http://x/page.html",
                               data=b"\x89PNG" + b"y" * 9000, content_type="image/png",
                               kind="page_screenshot"),
                ExtractedImage(caption="dead", url="http://x/dead.png", data=None),
            ],
        )
        delivered = env._record_web_media([page])
        assert len(delivered) == 1  # only the real figure
        # The returned descriptors are what web_search records in its metadata,
        # so the rollout JSONL says which figure was shown, not just how many.
        assert delivered[0]["caption"] == "Fig 1"
        assert delivered[0]["source_url"] == "http://x/f1.png"
        assert delivered[0]["path"].endswith(".png")
        media = [m for m in env._accumulated_media if m.get("role") == "web_search_figure"]
        assert len(media) == 1
        assert media[0]["caption"] == "Fig 1"
        assert media[0]["source_url"] == "http://x/f1.png"
        # the bytes were written to disk and referenced by path
        assert Path(media[0]["path"]).exists()
        # …under WEB_FIGURE_DIR, never under the perceive artifact root
        assert Path(media[0]["path"]).is_relative_to(tmp_path)
        assert "perceive-should-not-be-used" not in media[0]["path"]
    finally:
        env.close()


def test_c3_condition_enables_web_search_without_kb(monkeypatch):
    """C3 = perceive + web_search, no KB: the open-web sibling of C2."""
    monkeypatch.setenv("SERPER_API_KEY", "test-key-not-used")
    env = surgagent.make(
        "SurgAgentGym/SurgAgentGymEnv-v0", condition="C3", visual_config="V1"
    )
    try:
        resolved = env._resolved_tool_names()
        assert "web_search" in resolved
        assert "perceive" in resolved
        assert "retrieve" not in resolved
        assert env.env_config.kb.enabled is False
        assert "web_search" in env._build_toolbox()._tools
    finally:
        env.close()


def test_c2_metadata_records_resolved_retrieve_tool(monkeypatch):
    class FakeKB:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr("envs.surgagentgym.env.SurgKnowKB", FakeKB)
    c2_env = surgagent.make(
        "SurgAgentGym/SurgAgentGymEnv-v0",
        condition="C2",
        visual_config="V1",
    )
    try:
        obs, _ = c2_env.reset()
        assert c2_env.env_config.toolbox.tools == ["perceive"]
        assert c2_env.env_config.toolbox.resolved_tools == [
            "perceive",
            "retrieve",
            "submit",
        ]
        assert {tool["name"] for tool in obs["available_tools"]} == {
            "perceive",
            "retrieve",
            "submit",
        }
    finally:
        c2_env.close()


def test_c2r_registers_retrieve_without_perceive(monkeypatch):
    class FakeKB:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr("envs.surgagentgym.env.SurgKnowKB", FakeKB)
    c2r_env = surgagent.make(
        "SurgAgentGym/SurgAgentGymEnv-v0",
        condition="C2R",
        visual_config="V1",
    )
    try:
        obs, _ = c2r_env.reset()
        assert c2r_env.env_config.toolbox.tools == []
        assert c2r_env.env_config.toolbox.resolved_tools == [
            "retrieve",
            "submit",
        ]
        assert {tool["name"] for tool in obs["available_tools"]} == {
            "retrieve",
            "submit",
        }
    finally:
        c2r_env.close()


def test_filter_proposals_coarse_excludes_border_spanning_artifacts():
    raw = RawPerception(
        proposals=[
            _bbox_proposal(
                "full",
                score=0.97,
                area_ratio=0.3136,
                x1=0.0,
                y1=0.0,
                w=854.0,
                h=479.0,
            ),
            _bbox_proposal(
                "strip",
                score=0.91,
                area_ratio=0.1534,
                x1=0.0,
                y1=0.0,
                w=206.0,
                h=479.0,
            ),
            _bbox_proposal(
                "kept",
                score=0.88,
                area_ratio=0.042,
                x1=240.0,
                y1=120.0,
                w=140.0,
                h=90.0,
            ),
        ],
        image_width=854,
        image_height=480,
    )

    coarse = filter_proposals(raw, "coarse")
    fine = filter_proposals(raw, "fine")

    assert [proposal.proposal_id for proposal in coarse] == ["kept"]
    assert [proposal.proposal_id for proposal in fine] == ["full", "strip", "kept"]


class TestRegistry:
    def test_make_surgknow_env(self, env):
        assert env is not None

    def test_make_no_tool_env(self, no_tool_env):
        assert no_tool_env is not None
        assert no_tool_env.env_config.mode == "no_tool"
        assert no_tool_env.env_config.toolbox.tools == []
        assert no_tool_env.env_config.toolbox.resolved_tools == []
        assert no_tool_env.env_config.kb.enabled is False

    def test_make_unknown_raises(self):
        with pytest.raises(KeyError):
            surgagent.make("SurgAgentGym/DoesNotExist-v0")

    def test_spec(self):
        s = surgagent.spec("SurgAgentGym/SurgAgentGymEnv-v0")
        assert s.id == "SurgAgentGym/SurgAgentGymEnv-v0"
        assert s.max_steps == 10

    def test_no_tool_spec(self):
        s = surgagent.spec("SurgAgentGym/SurgAgentGymNoToolEnv-v0")
        assert s.id == "SurgAgentGym/SurgAgentGymNoToolEnv-v0"
        assert s.max_steps == 1


class TestEnvInterface:
    def test_reset_returns_obs_and_info(self, env):
        obs, info = env.reset()
        assert isinstance(obs, dict)
        assert isinstance(info, dict)
        assert "goal" in obs
        assert "available_tools" in obs
        assert "chat_messages" in obs

    def test_step_lookup(self, env):
        env.reset()
        obs, reward, terminated, truncated, info = env.step("lookup", keyword="trocar")
        assert isinstance(obs, dict)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert info["tool_success"] is True
        assert "trocar" in obs.get("output", "").lower()

    def test_no_tool_env_uses_no_tool_system_config(self, no_tool_env):
        obs, _ = no_tool_env.reset()
        assert obs["available_tools"] == []
        assert obs["system_config"] == {
            "mode": "no_tool",
            "tools": [],
        }
        assert no_tool_env.env_config.mode == "no_tool"
        assert no_tool_env.env_config.toolbox.tools == []
        assert no_tool_env.env_config.toolbox.resolved_tools == []
        assert no_tool_env.env_config.kb.enabled is False
        assert no_tool_env.env_config.reward.type == "binary"

    def test_no_tool_env_exposes_task_name_in_metadata(self, no_tool_env):
        obs, _ = no_tool_env.reset(options={"task": {
            "goal": "Locate all instruments in this frame.",
            "metadata": {"task": "tool_localization"},
        }})
        assert obs["metadata"]["task"] == "tool_localization"

    def test_configure_c0_v1_gates_lookup_tool(self):
        configured_env = surgagent.make(
            "SurgAgentGym/SurgAgentGymEnv-v0",
            condition="C1",
            visual_config="V1",
        )
        try:
            obs, _ = configured_env.reset()
            initial_tools = {tool["name"] for tool in obs["available_tools"]}
            assert "lookup" in initial_tools
            initial_system_tools = set(obs["system_config"]["tools"])
            assert "lookup" in initial_system_tools
            assert "submit" in initial_system_tools
            assert configured_env.env_config.condition == "C1"
            assert configured_env.env_config.kb.enabled is True

            configured_env.configure(condition="C0", visual_config="V1")
            obs, _ = configured_env.reset()
            c0_tools = {tool["name"] for tool in obs["available_tools"]}
            assert {"perceive", "submit"}.issubset(c0_tools)
            assert "lookup" not in c0_tools
            c0_system_config = obs["system_config"]
            assert set(c0_system_config.keys()) == {"condition", "visual_config", "tools"}
            assert c0_system_config["condition"] == "C0"
            assert c0_system_config["visual_config"] == "V1"
            assert "lookup" not in set(c0_system_config["tools"])
            assert configured_env.env_config.condition == "C0"
            assert configured_env.env_config.visual_config == "V1"
            assert configured_env.env_config.toolbox.tools == ["perceive"]
            assert configured_env.env_config.kb.enabled is False
        finally:
            configured_env.close()

    def test_c0_v1_perceive_reports_backend_metadata(self, tmp_path):
        from PIL import Image

        image_path = tmp_path / "frame.png"
        Image.new("RGB", (64, 48), (32, 32, 32)).save(image_path, "PNG")

        c0_env = surgagent.make(
            "SurgAgentGym/SurgAgentGymEnv-v0",
            condition="C0",
            visual_config="V1",
        )
        task = {
            "id": "perceive-0",
            "goal": "Identify the instrument in the frame.",
            "answer": [{"instrument": "grasper", "x1": 0.1, "y1": 0.2, "w": 0.3, "h": 0.4}],
            "context": {"task": "tool_localization"},
            "media": [{"kind": "image", "role": "primary", "path": str(image_path)}],
        }
        try:
            c0_env.reset(options={"task": task})

            c0_env._perception_backend.infer = lambda **_: RawPerception(  # noqa: SLF001
                proposals=[
                    _raw_proposal("p0", score=0.99, area_ratio=0.03, center_x=700.0, center_y=250.0),
                    _raw_proposal("p1", score=0.91, area_ratio=0.015, center_x=350.0, center_y=650.0),
                ],
                image_width=1000,
                image_height=1000,
                backend_metadata={"model_id": "facebook/sam-vit-base"},
            )

            obs, reward, terminated, truncated, info = c0_env.step(
                "perceive",
                granularity="coarse",
            )
            assert isinstance(obs, dict)
            assert isinstance(reward, float)
            assert isinstance(terminated, bool)
            assert isinstance(truncated, bool)
            assert info["tool_success"] is True
            assert info["tool_metadata"]["visual_config"] == "V1"
            assert info["tool_metadata"]["backend"] == "sam_proposal"
            assert info["tool_metadata"]["model_used"] is True
            assert obs["output"]["proposal_count"] == 2
            assert obs["output"]["mean_mask_confidence"] == 0.95
            assert "Detected 2 candidate regions" in obs["output"]["scene_description"]
        finally:
            c0_env.close()

    def test_perceive_original_frame_alias_resolves_to_current(self, tmp_path):
        image_path = tmp_path / "frame.png"
        image_path.write_bytes(b"not-a-real-image")

        env = surgagent.make(
            "SurgAgentGym/SurgAgentGymEnv-v0",
            condition="C1",
            visual_config="V1",
        )
        task = {
            "id": "perceive-original-alias",
            "goal": "Inspect the frame.",
            "answer": "ok",
            "media": [{"kind": "image", "role": "primary", "path": str(image_path)}],
        }
        try:
            env.reset(options={"task": task})

            assert env._normalize_perceive_frame("original") == "current"
            assert env._resolve_image_path("original") == env._resolve_image_path("current")
        finally:
            env.close()

    def test_perceive_coarse_and_fine_apply_different_limits(self, tmp_path):
        from PIL import Image

        image_path = tmp_path / "frame.png"
        Image.new("RGB", (64, 48), (32, 32, 32)).save(image_path, "PNG")

        c0_env = surgagent.make(
            "SurgAgentGym/SurgAgentGymEnv-v0",
            condition="C0",
            visual_config="V1",
        )
        task = {
            "id": "perceive-density",
            "goal": "Inspect the frame.",
            "answer": "ok",
            "media": [{"kind": "image", "role": "primary", "path": str(image_path)}],
        }
        try:
            c0_env.reset(options={"task": task})
            proposals = [
                _raw_proposal(
                    f"p{idx}",
                    score=0.99 - (idx * 0.01),
                    area_ratio=0.02 + (idx * 0.002),
                    center_x=100.0 + (idx * 20.0),
                    center_y=200.0 + (idx * 10.0),
                )
                for idx in range(12)
            ]
            c0_env._perception_backend.infer = lambda **_: RawPerception(  # noqa: SLF001
                proposals=proposals,
                image_width=1000,
                image_height=1000,
            )

            coarse_obs, _, _, _, _ = c0_env.step("perceive", granularity="coarse")
            fine_obs, _, _, _, _ = c0_env.step("perceive", granularity="fine")

            assert coarse_obs["output"]["proposal_count"] == 10
            assert fine_obs["output"]["proposal_count"] == 12
            assert fine_obs["output"]["mean_mask_confidence"] > 0.0
        finally:
            c0_env.close()

    def test_perceive_fails_without_fallback_when_image_is_missing(self):
        c0_env = surgagent.make(
            "SurgAgentGym/SurgAgentGymEnv-v0",
            condition="C0",
            visual_config="V1",
        )
        try:
            c0_env.reset(options={"task": {"id": "no-image", "goal": "Detect tool", "answer": "grasper"}})
            _, _, _, _, info = c0_env.step("perceive", granularity="coarse")
            assert info["tool_success"] is False
            assert "Model-backed perceive() failed" in info["tool_result"]["error"]
        finally:
            c0_env.close()

    def test_perceive_fails_when_model_errors(self, tmp_path):
        image_path = tmp_path / "frame.png"
        image_path.write_bytes(b"stub")

        c0_env = surgagent.make(
            "SurgAgentGym/SurgAgentGymEnv-v0",
            condition="C0",
            visual_config="V1",
        )
        task = {
            "id": "perceive-failure",
            "goal": "Identify instrument",
            "answer": "grasper",
            "media": [{"kind": "image", "role": "primary", "path": str(image_path)}],
        }
        try:
            c0_env.reset(options={"task": task})
            def _raise_model_failure(**_):
                raise RuntimeError("forced model failure")

            c0_env._perception_backend.infer = _raise_model_failure
            _, _, _, _, info = c0_env.step("perceive", granularity="fine")
            assert info["tool_success"] is False
            assert info["tool_metadata"]["model_used"] is False
            assert "forced model failure" in (info["tool_metadata"]["model_error"] or "")
        finally:
            c0_env.close()

    def test_step_unknown_tool(self, env):
        env.reset()
        obs, reward, terminated, truncated, info = env.step("nonexistent_tool")
        assert info["tool_success"] is False

    def test_perceive_repeat_hint_uses_registered_tools(self):
        env = surgagent.make(
            "SurgAgentGym/SurgAgentGymEnv-v0",
            condition="C1",
            visual_config="V1",
        )
        try:
            env._perceive_call_history = [{
                "frame": "current",
                "frame_key": env._perceive_frame_key("current"),
                "granularity": "coarse",
                "is_multiframe": False,
                "step": 1,
            }]

            result = env._perceive_guardrail_result(
                error="Repeated perceive call rejected.",
                frame="current",
                granularity="coarse",
                is_multiframe=False,
            )

            hint = result.metadata["action_hint"]
            assert "perceive(frame='current', granularity='coarse')" in hint
            assert "perceive(frame='current', granularity='fine')" in hint
            assert "submit" in hint
            assert "retrieve" not in hint
            assert "lookup" not in hint
        finally:
            env.close()

    def test_submit_terminates(self, env):
        env.reset()
        obs, reward, terminated, truncated, info = env.step("submit", answer="CO2")
        assert terminated is True

    def test_submit_correct_answer_reward(self, env):
        env.reset(options={"task": {"id": "t0", "goal": "What is pneumoperitoneum?", "answer": "CO2"}})
        _, reward, terminated, _, _ = env.step("submit", answer="CO2 gas is used")
        assert terminated is True
        assert reward == 1.0

    def test_submit_wrong_answer_no_reward(self, env):
        env.reset(options={"task": {"id": "t0", "goal": "What is pneumoperitoneum?", "answer": "CO2"}})
        _, reward, terminated, _, _ = env.step("submit", answer="nitrogen")
        assert terminated is True
        assert reward == 0.0

    def test_reset_accepts_task_instance(self, env):
        task = TaskInstance(
            id="cholec80-tool-0",
            data={
                "goal": "Identify the surgical tools in this frame.",
                "answer": "Grasper",
                "media": [
                    {"kind": "video", "role": "source", "path": "data/cholec80/videos/video01.mp4"},
                    {"kind": "image", "role": "primary", "path": "data/cholec80/frames/video01/frame_000000.jpg"},
                ],
                "context": {"dataset": "cholec80", "task": "tool_detection"},
            },
        )
        obs, _ = env.reset(options={"task": task})
        assert obs["goal"] == "Identify the surgical tools in this frame."
        assert obs["media"][0]["path"].endswith("video01.mp4")
        assert obs["context"]["task"] == "tool_detection"

    def test_step_preserves_goal_and_context_after_first_turn(self, env):
        """``goal`` and ``context`` must persist into post-step obs; ``media``
        deliberately does not (only step-0 carries task media — overlays from
        perceive accumulate via ``_accumulated_media`` instead, see
        ``_task_observation`` for the rationale)."""
        task = TaskInstance(
            id="cholec80-tool-0",
            data={
                "goal": "Identify the surgical tools in this frame.",
                "answer": "Grasper",
                "media": [
                    {"kind": "video", "role": "source", "path": "data/cholec80/videos/video01.mp4"},
                    {"kind": "image", "role": "primary", "path": "data/cholec80/frames/video01/frame_000000.jpg"},
                ],
                "context": {"dataset": "cholec80", "task": "tool_detection"},
            },
        )
        # Step 0 obs (the initial reset observation) should still carry the
        # full task media list, since the agent needs to see the frames at
        # least once. Subsequent obs only carries perceive overlays.
        initial_obs, _ = env.reset(options={"task": task})
        assert initial_obs["goal"] == "Identify the surgical tools in this frame."
        assert len(initial_obs["media"]) == 2
        assert initial_obs["context"]["task"] == "tool_detection"

        # After a tool call, goal/context must still be present, but media
        # should only carry overlays (none here, since retrieve does not
        # produce visual artifacts).
        obs, _, _, _, _ = env.step(
            "retrieve",
            query="trocar",
            knowledge_type="declarative",
            source_type="textbook",
        )
        assert obs["goal"] == "Identify the surgical tools in this frame."
        assert obs["context"]["task"] == "tool_detection"
        # No perceive call → no overlays → media key absent or empty.
        assert not obs.get("media")

    def test_legacy_context_keeps_non_image_fields(self, env):
        task = TaskInstance(
            id="legacy-mm-0",
            data={
                "goal": "Inspect the frame.",
                "answer": "ok",
                "context": {
                    "dataset": "cholec80",
                    "task": "tool_detection",
                    "frame_path": "data/cholec80/frames/video01/frame_000000.jpg",
                    "frame_index": 0,
                    "timestamp_sec": 0.0,
                    "extra_info": {"source": "legacy"},
                },
            },
        )
        obs, _ = env.reset(options={"task": task})
        assert "frame_path" not in obs["context"]
        assert obs["context"]["frame_index"] == 0
        assert obs["context"]["timestamp_sec"] == 0.0
        assert obs["context"]["extra_info"] == {"source": "legacy"}

    def test_truncation_at_max_steps(self, env):
        env.reset()
        truncated = False
        info: dict = {}
        for _ in range(env.max_steps):
            _, _, terminated, truncated, info = env.step("lookup", keyword="trocar")
            if terminated or truncated:
                break
        assert truncated is True
        # Truncation without a submit should be tagged as max_steps_exceeded.
        assert info.get("termination_task") == "max_steps_exceeded"

    def test_force_submit_window_narrows_available_tools(self, env):
        """Last FORCE_SUBMIT_WINDOW steps: obs.available_tools narrowed to submit.

        Issue #100 follow-up: locks the ``never submit`` escape path so the
        submit rate matches the no-tool baseline's 100%.
        """
        from envs.surgagentgym.env import FORCE_SUBMIT_WINDOW  # noqa: PLC0415

        env.reset()
        steps_before_window = env.max_steps - FORCE_SUBMIT_WINDOW

        # Before the window: all tools should still be available.
        obs = None
        for _ in range(steps_before_window - 1):
            obs, _, _, _, _ = env.step("lookup", keyword="trocar")
        assert obs is not None
        tool_names = {t.get("name") for t in obs.get("available_tools", [])}
        assert "lookup" in tool_names or "perceive" in tool_names  # pre-window
        assert not obs.get("force_submit", {}).get("active", False)

        # Step that crosses INTO the window → available_tools narrowed.
        obs, _, _, _, _ = env.step("lookup", keyword="trocar")
        tool_names_in = {t.get("name") for t in obs.get("available_tools", [])}
        assert tool_names_in == {"submit"}
        assert obs.get("force_submit", {}).get("active") is True

    def test_forced_submit_is_tagged(self, env):
        """A submit issued inside the force window is tagged ``forced_submit``."""
        from envs.surgagentgym.env import FORCE_SUBMIT_WINDOW  # noqa: PLC0415

        env.reset()
        # Burn steps until we're inside the force window, then submit.
        steps_into_window = env.max_steps - FORCE_SUBMIT_WINDOW
        for _ in range(steps_into_window):
            env.step("lookup", keyword="trocar")
        _, _, terminated, _, info = env.step("submit", answer="final")
        assert terminated is True
        assert info.get("termination_task") == "forced_submit"
        assert info.get("force_submit_window_active") is True

    def test_voluntary_submit_tagged_success(self, env):
        """Submit before the force window → ``success``, not ``forced_submit``."""
        env.reset()
        _, _, terminated, _, info = env.step("submit", answer="early answer")
        assert terminated is True
        assert info.get("termination_task") == "success"
        assert info.get("force_submit_window_active") is False

    def test_chat_history_grows(self, env):
        env.reset()
        assert len(env.chat) == 0
        env.step("lookup", keyword="laparoscopy")
        assert len(env.chat) >= 2  # assistant action + tool response

    def test_render_does_not_raise(self, env, capsys):
        env.reset()
        env.step("lookup", keyword="trocar")
        env.render()
        captured = capsys.readouterr()
        assert "TOOL" in captured.out.upper() or "ASSISTANT" in captured.out.upper()


class TestNoToolEnvInterface:
    def test_reset_returns_empty_tool_list(self, no_tool_env):
        obs, info = no_tool_env.reset()
        assert isinstance(obs, dict)
        assert isinstance(info, dict)
        assert obs["available_tools"] == []

    def test_step_direct_answer_terminates(self, no_tool_env):
        no_tool_env.reset(options={"task": {"id": "t0", "goal": "What is pneumoperitoneum?", "answer": "CO2"}})
        obs, reward, terminated, truncated, info = no_tool_env.step("CO2 gas")
        assert terminated is True
        assert truncated is False
        assert reward == 1.0
        assert info["tool_success"] is True
        assert obs["output"] == "CO2 gas"

    def test_step_accepts_answer_param_for_compatibility(self, no_tool_env):
        no_tool_env.reset(options={"task": {"id": "t0", "goal": "What is pneumoperitoneum?", "answer": "CO2"}})
        obs, reward, terminated, _, _ = no_tool_env.step("submit", answer="CO2")
        assert terminated is True
        assert reward == 1.0
        assert obs["output"] == "CO2"

    def test_initial_obs_carries_media_and_context(self, no_tool_env):
        """No-tool env terminates after one step and the post-step obs is the
        terminal answer payload, not a re-observation. The relevant
        contract is that the reset observation still carries the full task
        media + context so the agent can see them on its single chance to
        act."""
        task = TaskInstance(
            id="cholec80-tool-0",
            data={
                "goal": "Identify the surgical tools in this frame.",
                "answer": "Grasper",
                "media": [
                    {"kind": "video", "role": "source", "path": "data/cholec80/videos/video01.mp4"},
                    {"kind": "image", "role": "primary", "path": "data/cholec80/frames/video01/frame_000000.jpg"},
                ],
                "context": {"dataset": "cholec80", "task": "tool_detection"},
            },
        )
        initial_obs, _ = no_tool_env.reset(options={"task": task})
        assert initial_obs["goal"] == "Identify the surgical tools in this frame."
        assert len(initial_obs["media"]) == 2
        assert initial_obs["context"]["task"] == "tool_detection"
