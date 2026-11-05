"""Unit tests for the proposal-first SAM backend helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from surgagent.toolbox.sam_proposal_backend import Sam2ProposalBackend


class _DummyImage:
    size = (10, 10)


def test_infer_normalizes_mask_generation_outputs():
    backend = Sam2ProposalBackend()
    backend._load_image = lambda _path: _DummyImage()  # noqa: SLF001
    backend._ensure_mask_generator = lambda: lambda _image, **_kwargs: [  # noqa: SLF001
        {
            "mask": np.array(
                [
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
                    [0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
                    [0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                ]
            ),
            "score": 0.91,
        }
    ]

    raw = backend.infer("unused.png")

    assert len(raw.proposals) == 1
    proposal = raw.proposals[0]
    assert proposal.proposal_id == "1"
    assert proposal.score == 0.91
    assert proposal.bbox.to_dict() == {"x1": 6.0, "y1": 2.0, "w": 3.0, "h": 3.0}
    assert proposal.mask_area == 9
    assert proposal.area_ratio == 0.09
    assert raw.backend_metadata["backend"] == "sam2_proposal"


def test_infer_uses_explicit_bbox_when_mask_is_missing():
    backend = Sam2ProposalBackend()
    backend._load_image = lambda _path: _DummyImage()  # noqa: SLF001
    backend._ensure_mask_generator = lambda: lambda _image, **_kwargs: [  # noqa: SLF001
        {"bbox": [1.0, 2.0, 5.0, 7.0], "score": 0.8}
    ]

    raw = backend.infer("unused.png")

    assert len(raw.proposals) == 1
    proposal = raw.proposals[0]
    assert proposal.bbox.to_dict() == {"x1": 1.0, "y1": 2.0, "w": 4.0, "h": 5.0}
    assert proposal.mask_area == 20
    assert proposal.area_ratio == 0.2


def test_infer_reads_scores_and_bboxes_from_array_outputs():
    backend = Sam2ProposalBackend()
    backend._load_image = lambda _path: _DummyImage()  # noqa: SLF001
    backend._ensure_mask_generator = lambda: lambda _image, **_kwargs: {  # noqa: SLF001
        "masks": [
            np.array(
                [
                    [0, 0, 0, 0],
                    [0, 1, 1, 0],
                    [0, 1, 1, 0],
                    [0, 0, 0, 0],
                ]
            ),
            np.array(
                [
                    [0, 0, 0, 0],
                    [1, 1, 0, 0],
                    [1, 1, 0, 0],
                    [0, 0, 0, 0],
                ]
            ),
        ],
        "scores": np.array([0.93, 0.41]),
        "bboxes": np.array([[1.0, 1.0, 3.0, 3.0], [0.0, 1.0, 2.0, 3.0]]),
    }

    raw = backend.infer("unused.png")

    assert [proposal.score for proposal in raw.proposals] == [0.93, 0.41]
    assert raw.proposals[0].bbox.to_dict() == {"x1": 1.0, "y1": 1.0, "w": 2.0, "h": 2.0}


def test_public_dict_normalizes_bbox_and_center_to_unit_interval():
    """Public proposals should emit bbox / center in [0, 1] so agents can paste
    them into submit() answers for localization tasks whose GT is normalized.
    """
    from surgagent.toolbox.perception_backend import (  # noqa: PLC0415
        ProposalBBox,
        ProposalCenter,
        RawProposal,
    )

    prop = RawProposal(
        proposal_id="1",
        score=0.9,
        bbox=ProposalBBox(x1=50.0, y1=20.0, w=25.0, h=10.0),
        mask_area=250,
        area_ratio=0.125,
        center=ProposalCenter(x=62.5, y=25.0),
    )
    public = prop.to_public_dict(image_width=100, image_height=50)

    assert public["bbox"] == {"x1": 0.5, "y1": 0.4, "w": 0.25, "h": 0.2}
    assert public["center"] == {"x": 0.625, "y": 0.5}
    assert public["mask_area"] == 250  # mask_area stays in pixels²
    assert public["area_ratio"] == 0.125  # already a [0, 1] ratio


def test_public_dict_falls_back_to_pixels_without_image_dims():
    """Defensive fallback when backend fails to populate image_width/height:
    still emit a valid dict rather than divide-by-zero.
    """
    from surgagent.toolbox.perception_backend import (  # noqa: PLC0415
        ProposalBBox,
        ProposalCenter,
        RawProposal,
    )

    prop = RawProposal(
        proposal_id="1",
        score=0.9,
        bbox=ProposalBBox(x1=50.0, y1=20.0, w=25.0, h=10.0),
        mask_area=250,
        area_ratio=0.125,
        center=ProposalCenter(x=62.5, y=25.0),
    )
    public = prop.to_public_dict()  # no dims

    assert public["bbox"] == {"x1": 50.0, "y1": 20.0, "w": 25.0, "h": 10.0}
    assert public["center"] == {"x": 62.5, "y": 25.0}
