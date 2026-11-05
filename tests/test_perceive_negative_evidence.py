"""Regression tests: perceive must be able to report "nothing here".

``filter_proposals`` used to restore the *unfiltered* candidate list whenever
every candidate was rejected. The intent was to never hand the agent an empty
result, but the effect was inverted protection: a frame whose candidates were
all junk got 100% of that junk back, while a frame with at least one good
candidate kept only ~55%. It also made an empty result structurally impossible
(0 of 96 calls in the C1/C3 sweep), so the negative-evidence path that
``_run_perceive`` and the tool description already implement was unreachable.

Also covered here: the scene description reports counts and size bands only. It
used to append a centroid-derived location ("Highest-score proposals are near
center"), which restated the exact ``bbox``/``center`` already in the JSON in a
lossier form, re-ranked by raw score while the list and the overlay marks are
ordered by score x area_ratio, and described a frame-spanning box identically to
a genuinely central small one.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from envs.surgagentgym.tools.perceive import (  # noqa: E402
    build_scene_description,
    filter_proposals,
)
from surgagent.toolbox.perception_backend import (  # noqa: E402
    ProposalBBox,
    ProposalCenter,
    RawPerception,
    RawProposal,
)

WIDTH, HEIGHT = 854, 480


def _proposal(pid: str, *, score: float, area_ratio: float,
              x1: float, y1: float, w: float, h: float) -> RawProposal:
    return RawProposal(
        proposal_id=pid,
        score=score,
        bbox=ProposalBBox(x1=x1, y1=y1, w=w, h=h),
        mask_area=int(area_ratio * WIDTH * HEIGHT),
        area_ratio=area_ratio,
        center=ProposalCenter(x=x1 + w / 2.0, y=y1 + h / 2.0),
    )


def _raw(proposals: list[RawProposal]) -> RawPerception:
    return RawPerception(
        proposals=proposals, image_width=WIDTH, image_height=HEIGHT,
        backend_metadata={},
    )


def _all_junk() -> list[RawProposal]:
    """The real cholec80-video51-028675 return: full frame + two specular glints."""
    return [
        _proposal("1", score=0.994, area_ratio=0.2393,
                  x1=0.0, y1=0.0, w=float(WIDTH), h=float(HEIGHT)),
        _proposal("2", score=0.894, area_ratio=0.0034,
                  x1=0.68 * WIDTH, y1=0.02 * HEIGHT, w=0.05 * WIDTH, h=0.12 * HEIGHT),
        _proposal("3", score=0.835, area_ratio=0.0004,
                  x1=0.42 * WIDTH, y1=0.34 * HEIGHT, w=0.02 * WIDTH, h=0.03 * HEIGHT),
    ]


# ─── negative evidence ──────────────────────────────────────────────────

def test_coarse_returns_empty_when_every_candidate_is_rejected():
    """No fallback: rejecting everything must yield an empty list."""
    assert filter_proposals(_raw(_all_junk()), "coarse") == []


def test_fine_returns_empty_when_every_candidate_is_rejected():
    below = [
        _proposal("1", score=0.99, area_ratio=0.00001,
                  x1=10.0, y1=10.0, w=2.0, h=2.0),
    ]
    assert filter_proposals(_raw(below), "fine") == []


def test_empty_result_is_described_as_negative_evidence():
    kept = filter_proposals(_raw(_all_junk()), "coarse")
    assert build_scene_description(kept) == "No candidate regions were proposed."


def test_a_single_good_candidate_still_survives():
    """The guard must not over-fire: one valid region is still returned."""
    proposals = _all_junk() + [
        _proposal("good", score=0.88, area_ratio=0.042,
                  x1=240.0, y1=120.0, w=140.0, h=90.0),
    ]
    kept = filter_proposals(_raw(proposals), "coarse")
    assert [p.proposal_id for p in kept] == ["good"]


# ─── scene description honesty ──────────────────────────────────────────

def test_scene_description_makes_no_spatial_claim():
    """Counts and sizes only — locating a region is the VLM's job.

    A full-frame box and a genuinely central small box both have their centroid
    at (0.5, 0.5), so any centroid-derived phrase describes them identically.
    Rather than pick a threshold for "too big to localize", say nothing.
    """
    full = _proposal("1", score=0.99, area_ratio=0.30,
                     x1=0.0, y1=0.0, w=float(WIDTH), h=float(HEIGHT))
    tiny_centred = _proposal("2", score=0.90, area_ratio=0.01,
                             x1=0.45 * WIDTH, y1=0.45 * HEIGHT,
                             w=0.10 * WIDTH, h=0.10 * HEIGHT)

    for proposals in ([full], [tiny_centred], [full, tiny_centred]):
        description = build_scene_description(proposals)
        for word in ("near", "center", "upper", "lower", "left", "right"):
            assert word not in description, f"{word!r} in {description!r}"

    assert build_scene_description([full]).startswith("Detected 1 candidate region:")


def test_scene_description_counts_by_size_band():
    small = _proposal("1", score=0.9, area_ratio=0.001,
                      x1=10.0, y1=10.0, w=20.0, h=20.0)
    medium = _proposal("2", score=0.9, area_ratio=0.02,
                       x1=10.0, y1=10.0, w=60.0, h=60.0)
    large = _proposal("3", score=0.9, area_ratio=0.10,
                      x1=10.0, y1=10.0, w=120.0, h=120.0)
    description = build_scene_description([small, medium, large])
    assert description == (
        "Detected 3 candidate regions: 1 small, 1 medium, 1 large."
    )


# ─── dark-region rejection ──────────────────────────────────────────────

def _dark(pid: str, fraction: float | None) -> RawProposal:
    """A geometrically unremarkable region, varying only in how black it is."""
    p = _proposal(pid, score=0.99, area_ratio=0.03,
                  x1=0.0, y1=0.0, w=0.25 * WIDTH, h=0.12 * HEIGHT)
    p.dark_pixel_fraction = fraction
    return p


def test_mostly_black_regions_are_rejected():
    """The endoscope letterbox passes every geometric check but holds nothing.

    SAM scores mask quality, so a crisp uniform border comes back near 1.0 —
    24 of 343 proposals in the C1/C3 sweep were >=90% black, all scoring
    0.96-0.99.
    """
    assert filter_proposals(_raw([_dark("black", 1.0)]), "coarse") == []
    assert filter_proposals(_raw([_dark("black", 0.83)]), "coarse") == []
    assert filter_proposals(_raw([_dark("black", 1.0)]), "fine") == []


def test_regions_below_the_dark_threshold_survive():
    kept = filter_proposals(_raw([_dark("lit", 0.1)]), "coarse")
    assert [p.proposal_id for p in kept] == ["lit"]


def test_unmeasured_darkness_does_not_reject():
    """``None`` means "not measured" — filter on evidence, not on its absence."""
    kept = filter_proposals(_raw([_dark("unknown", None)]), "coarse")
    assert [p.proposal_id for p in kept] == ["unknown"]
