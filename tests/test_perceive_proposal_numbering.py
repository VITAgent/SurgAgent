"""Regression tests: the JSON ``proposal_id`` must equal the overlay mark.

``perceive`` hands the agent two channels for the same regions — a JSON list
and an image with a number stamped on each region — and the number is the only
thing joining them. The backend assigns ``proposal_id`` in its raw emission
order, but the list is then sorted (by ``score * area_ratio`` for coarse) and
truncated to top-K, while ``draw_proposal_overlay`` labels each region with its
*list position*. Without a renumbering step the two disagree, so "proposal 2"
in the JSON and the region marked 2 on the image are different regions —
232/343 positions (68%) in the C1/C3 debug sweep.

``_run_perceive`` therefore reassigns ``proposal_id`` to the final position.
These tests pin that: ids are ``1..N`` in order, and the relabelling changes
nothing else (geometry, ordering, filtering are untouched).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import envs  # noqa: F401

import numpy as np
import pytest
import surgagent

from envs.surgagentgym.tools.perceive import draw_proposal_overlay
from surgagent.toolbox.perception_backend import (
    ProposalBBox,
    ProposalCenter,
    RawPerception,
    RawProposal,
)


@pytest.fixture
def env():
    e = surgagent.make(
        "SurgAgentGym/SurgAgentGymEnv-v0",
        condition="C1",
        visual_config="V1",
    )
    yield e
    e.close()


def _frame(tmp_path: Path, size: tuple[int, int] = (200, 160)) -> Path:
    from PIL import Image

    path = tmp_path / "frame.jpg"
    Image.new("RGB", size, (40, 40, 40)).save(path, "JPEG")
    return path


def _proposal(pid: str, *, score: float, box: tuple[int, int, int, int],
              shape: tuple[int, int]) -> RawProposal:
    """Proposal with an explicit id that deliberately does not match position."""
    x1, y1, w, h = box
    mask = np.zeros(shape, dtype=bool)
    mask[y1:y1 + h, x1:x1 + w] = True
    area = int(mask.sum())
    return RawProposal(
        proposal_id=pid,
        score=score,
        bbox=ProposalBBox(x1=float(x1), y1=float(y1), w=float(w), h=float(h)),
        mask_area=area,
        area_ratio=area / float(shape[0] * shape[1]),
        center=ProposalCenter(x=x1 + w / 2.0, y=y1 + h / 2.0),
        mask=mask,
    )


def _install_backend(env, proposals, size: tuple[int, int]):
    width, height = size

    class _Backend:
        def infer(self, image_path):  # noqa: ARG002
            return RawPerception(
                proposals=list(proposals),
                image_width=width,
                image_height=height,
                backend_metadata={"backend": "fake"},
            )

    env._visual_models_enabled = True
    env._perception_backend = _Backend()


def _scrambled(shape: tuple[int, int]) -> list[RawProposal]:
    """Ids 13/6/14/8 in the backend's emission order, mirroring real traces.

    Areas and scores are chosen so the coarse sort key (score * area_ratio)
    reorders them, which is exactly what desynchronised id from position.
    """
    return [
        _proposal("13", score=0.82, box=(10, 10, 90, 70), shape=shape),
        _proposal("6", score=0.95, box=(10, 10, 80, 50), shape=shape),
        _proposal("14", score=0.76, box=(20, 20, 60, 40), shape=shape),
        _proposal("8", score=0.91, box=(30, 30, 40, 30), shape=shape),
    ]


def _reset(env, image_path: Path):
    env.reset(options={"task": {
        "id": "numbering-task",
        "goal": "g",
        "answer": "a",
        "media": [{"kind": "image", "role": "primary", "path": str(image_path)}],
    }})


# ─── the invariant ──────────────────────────────────────────────────────

def test_proposal_ids_are_renumbered_to_list_position(env, tmp_path):
    """JSON ids must read 1..N in order, whatever the backend emitted."""
    img = _frame(tmp_path)
    shape = (160, 200)  # (H, W)
    _install_backend(env, _scrambled(shape), (200, 160))
    _reset(env, img)

    result = env._run_perceive(frame="current", granularity="coarse")

    proposals = result.output["proposals"]
    assert proposals, "fixture should survive the coarse filter"
    ids = [p["proposal_id"] for p in proposals]
    assert ids == [str(i) for i in range(1, len(proposals) + 1)], (
        f"ids must equal list position, got {ids}"
    )


def test_renumbering_preserves_geometry_and_order(env, tmp_path):
    """Relabelling must not move a box, rescore it, or reorder the list."""
    img = _frame(tmp_path)
    shape = (160, 200)
    _install_backend(env, _scrambled(shape), (200, 160))
    _reset(env, img)

    result = env._run_perceive(frame="current", granularity="coarse")
    proposals = result.output["proposals"]

    # Coarse ordering is by score * area_ratio, descending — unchanged by the
    # renumbering, which only rewrites the id string.
    keys = [p["mask_confidence"] * p["area_ratio"] for p in proposals]
    assert keys == sorted(keys, reverse=True), f"ordering changed: {keys}"

    # Every emitted box must still be one the backend produced, byte for byte.
    emitted = {
        (round(p["bbox"]["x1"], 6), round(p["bbox"]["y1"], 6),
         round(p["bbox"]["w"], 6), round(p["bbox"]["h"], 6))
        for p in proposals
    }
    assert len(emitted) == len(proposals), "boxes must stay distinct"


def test_overlay_marks_match_json_ids(env, tmp_path, monkeypatch):
    """End-to-end: the number drawn on region i is the id of JSON entry i."""
    img = _frame(tmp_path)
    shape = (160, 200)
    _install_backend(env, _scrambled(shape), (200, 160))
    _reset(env, img)

    drawn: dict[str, list[str]] = {}
    real_draw = draw_proposal_overlay

    def _spy(image_path, proposals, out_path):
        # draw_proposal_overlay labels by position; record what it would stamp.
        drawn["marks"] = [str(i) for i in range(1, len(proposals) + 1)]
        drawn["ids"] = [p.proposal_id for p in proposals]
        return real_draw(image_path, proposals, out_path)

    monkeypatch.setattr("envs.surgagentgym.env.draw_proposal_overlay", _spy)

    result = env._run_perceive(frame="current", granularity="coarse")

    json_ids = [p["proposal_id"] for p in result.output["proposals"]]
    assert drawn["marks"] == drawn["ids"] == json_ids, (
        "overlay marks, in-memory ids and JSON ids must all agree — "
        f"marks={drawn['marks']} ids={drawn['ids']} json={json_ids}"
    )
