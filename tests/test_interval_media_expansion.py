"""Tests for interval-media expansion, incl. the sub-second ``"<N>fps"`` mode.

The compact JSONL stores only 1–2 endpoint frames plus an
``expand_interval_media`` flag; :func:`_expand_interval_media_if_needed`
rebuilds the frame grid at load time. Two regimes:

* per-second (``True`` / ``"1hz"`` / …) — one frame per integer second.
* sub-second (``"<N>fps"``, e.g. ``"8fps"``) — steps in frame-index space by
  ``round(video_fps / N)`` anchored on the endpoint ``frame_index`` values, so a
  short clip (e.g. HeiChole action recognition, 1.8 s @ 8 fps) yields the 16
  frames the prompt promises instead of just the 2 stored endpoints.

Regression guard: per-second output must be byte-identical to the pre-``fps``
behaviour, and single-image tasks (no flag) must be left untouched.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from surgagent.datasets.dataloader import (  # noqa: E402
    _expand_interval_media_if_needed,
    _interval_expansion_rate,
    _wants_interval_media_expansion,
)


def _img(path: str, frame_index: int, role: str) -> dict:
    return {
        "kind": "image",
        "role": role,
        "path": path,
        "mime_type": "image/jpeg",
        "frame_index": frame_index,
        "second_index": frame_index // 25,
        "timestamp_sec": frame_index / 25,
    }


def _record(media: list[dict], **meta) -> dict:
    return {"id": "t", "media": media, "metadata": meta}


# ─── gate / rate ────────────────────────────────────────────────────────

def test_gate_accepts_per_second_and_nfps():
    for v in (True, "1hz", "second_grid", "seconds", "8fps", "16fps"):
        assert _wants_interval_media_expansion({"expand_interval_media": v})
    for v in (None, False, "2", "fps", "eightfps"):
        assert not _wants_interval_media_expansion({"expand_interval_media": v})


def test_rate_only_for_nfps():
    assert _interval_expansion_rate({"expand_interval_media": "8fps"}) == 8
    assert _interval_expansion_rate({"expand_interval_media": "16fps"}) == 16
    # per-second modes carry no sub-second rate
    for v in (True, "1hz", "seconds", None, "0fps"):
        assert _interval_expansion_rate({"expand_interval_media": v}) is None


# ─── sub-second "<N>fps" ────────────────────────────────────────────────

def test_nfps_expands_short_clip_to_16_frames():
    """HeiChole action clip: 1.8 s @ 8 fps, endpoints frame 0 and 45 -> 16 frames."""
    rec = _record(
        [
            _img("heichole/frames_8fps/V/frame_000000.jpg", 0, "interval_start"),
            _img("heichole/frames_8fps/V/frame_000045.jpg", 45, "interval_end"),
        ],
        expand_interval_media="8fps",
        interval_start_sec=0.0,
        interval_end_sec=1.8,
        video_fps=25,
    )
    _expand_interval_media_if_needed(rec, rec["metadata"])
    imgs = [m for m in rec["media"] if m["kind"] == "image"]
    assert [m["frame_index"] for m in imgs] == list(range(0, 46, 3))  # 0,3,..,45
    assert len(imgs) == 16
    assert imgs[0]["role"] == "primary"
    assert imgs[-1]["role"] == "interval_end"
    assert imgs[1]["path"] == "heichole/frames_8fps/V/frame_000003.jpg"


def test_nfps_does_not_truncate_fractional_end():
    """int(1.8)=1 would drop the tail; endpoint frame_index must be honoured."""
    rec = _record(
        [
            _img("V/frame_000000.jpg", 0, "interval_start"),
            _img("V/frame_000045.jpg", 45, "interval_end"),
        ],
        expand_interval_media="8fps",
        interval_start_sec=0.0,
        interval_end_sec=1.8,
        video_fps=25,
    )
    _expand_interval_media_if_needed(rec, rec["metadata"])
    assert rec["media"][-1]["frame_index"] == 45


# ─── per-second regime unchanged ────────────────────────────────────────

def test_per_second_grid_unchanged():
    rec = _record(
        [
            _img("V/frame_000000.jpg", 0, "interval_start"),
            _img("V/frame_000075.jpg", 75, "interval_end"),
        ],
        expand_interval_media=True,
        interval_start_sec=0,
        interval_end_sec=3,
        video_fps=25,
    )
    _expand_interval_media_if_needed(rec, rec["metadata"])
    imgs = rec["media"]
    assert [m["frame_index"] for m in imgs] == [0, 25, 50, 75]
    assert [m["second_index"] for m in imgs] == [0, 1, 2, 3]
    assert imgs[0]["role"] == "primary"
    assert imgs[-1]["role"] == "interval_end"


def test_no_flag_leaves_media_untouched():
    media = [_img("V/frame_000010.jpg", 10, "primary")]
    rec = _record(copy.deepcopy(media))  # no expand_interval_media key
    _expand_interval_media_if_needed(rec, rec["metadata"])
    assert rec["media"] == media


def test_three_or_more_media_left_as_explicit_list():
    media = [_img(f"V/frame_{i:06d}.jpg", i, "primary") for i in (0, 25, 50)]
    rec = _record(copy.deepcopy(media), expand_interval_media="8fps",
                  interval_start_sec=0, interval_end_sec=2, video_fps=25)
    _expand_interval_media_if_needed(rec, rec["metadata"])
    assert rec["media"] == media  # 3 endpoints => untouched
