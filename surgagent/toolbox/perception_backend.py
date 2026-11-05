"""Shared types for proposal-first perception backends."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Bbox convention markers — mirror benchmarks.grounding_normalization, but
# duplicated here on purpose to keep surgagent.toolbox free of a benchmarks/
# import (and of the PIL dep that module pulls). New conventions should be
# added to both sides.
# ---------------------------------------------------------------------------

PERCEIVE_CONVENTION_NORMALIZED_01 = "normalized_01"
PERCEIVE_CONVENTION_NORMALIZED_1000 = "normalized_1000"
PERCEIVE_CONVENTION_QWEN_PIXEL_RESIZED = "qwen_pixel_resized"
PERCEIVE_CONVENTION_CLAUDE_PIXEL_RESIZED = "claude_pixel_resized"

PERCEIVE_CONVENTIONS: set[str] = {
    PERCEIVE_CONVENTION_NORMALIZED_01,
    PERCEIVE_CONVENTION_NORMALIZED_1000,
    PERCEIVE_CONVENTION_QWEN_PIXEL_RESIZED,
    PERCEIVE_CONVENTION_CLAUDE_PIXEL_RESIZED,
}


def _qwen_smart_resize(
    height: int, width: int, *, factor: int = 28,
    min_pixels: int | None = None, max_pixels: int | None = None,
) -> tuple[int, int]:
    """Inline copy of ``qwen_vl_utils.smart_resize`` — ``(resized_h, resized_w)``.

    Duplicated here (instead of importing from benchmarks) so the data-layer
    module stays free of PIL / benchmarks deps. Math is identical to the
    canonical implementation; keep the two sides in sync if either changes.
    """
    if min_pixels is None:
        min_pixels = factor * factor * 4
    if max_pixels is None:
        max_pixels = factor * factor * 1280
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / max(1, height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def _claude_resize_dims(
    height: int, width: int, *,
    max_long_edge: int = 1568, pad_multiple: int = 28,
) -> tuple[int, int]:
    """Return ``(resized_h, resized_w)`` per Anthropic's documented pipeline.

    The padded-canvas dimensions are not needed for coordinate emission — Claude
    reports coords in the resized (content) region, not the padded one.
    """
    longest = max(height, width)
    scale = 1.0 if longest <= max_long_edge else max_long_edge / float(longest)
    return int(round(height * scale)), int(round(width * scale))


@dataclass(frozen=True)
class ProposalBBox:
    x1: float
    y1: float
    w: float
    h: float

    def to_dict(self) -> dict[str, float]:
        return {
            "x1": float(self.x1),
            "y1": float(self.y1),
            "w": float(self.w),
            "h": float(self.h),
        }


@dataclass(frozen=True)
class ProposalCenter:
    x: float
    y: float

    def to_dict(self) -> dict[str, float]:
        return {
            "x": float(self.x),
            "y": float(self.y),
        }


@dataclass
class RawProposal:
    """One class-agnostic region proposal.

    ``score`` is the backend's own mask-quality estimate (SAM's
    ``predicted_iou`` / ``stability_score``), i.e. "how cleanly did I cut this
    boundary" — **not** "is there anything here". It is exposed to the agent as
    ``mask_confidence`` for that reason: a uniform dark border is one of the
    easiest things to segment and routinely scores ~0.99.

    ``dark_pixel_fraction`` is the share of pixels in the region that are
    essentially black, used to drop endoscope letterbox/vignette regions that
    pass every geometric check. ``None`` when the backend did not measure it.
    """

    proposal_id: str
    score: float
    bbox: ProposalBBox
    mask_area: int
    area_ratio: float
    center: ProposalCenter
    mask: Any = None
    dark_pixel_fraction: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_public_dict(
        self,
        *,
        image_width: int | None = None,
        image_height: int | None = None,
        convention: str = PERCEIVE_CONVENTION_NORMALIZED_01,
        smart_resize_factor: int = 28,
        claude_max_long_edge: int = 1568,
    ) -> dict[str, Any]:
        """Public dict shown to the agent.

        The coordinate frame is chosen by ``convention`` so grounding-aware
        models can paste proposal bboxes straight into their native output
        format (no client-side rescaling):

        * ``normalized_01`` (default): ``{bbox: {x1,y1,w,h}, center: {x,y}}``
          in ``[0, 1]`` relative to the original image. Matches the GT frame
          for ``tool_localization`` and is what all non-grounding contracts
          (OpenAIDirectAnswer, VLLMDirectAnswer, AnthropicDirectAnswer) see.
        * ``normalized_1000``: Qwen3-VL + InternVL2/3 family. Emits
          ``{bbox_2d: [x1, y1, x2, y2], center: [x, y]}`` as integers in
          ``[0, 1000]`` (xyxy, not xywh).
        * ``qwen_pixel_resized``: Qwen2.5-VL + Lingshu. Emits pixel
          ``bbox_2d`` / ``center`` after ``smart_resize(factor=28)``.
        * ``claude_pixel_resized``: Claude Haiku 4.5 / Sonnet 4.6. Emits
          pixel coords after ``claude_resize_dims`` (scale to long-edge
          ≤ ``claude_max_long_edge``, no pad — coordinates live in the
          resized content region only, per Anthropic's docs).

        Internal fields (``self.bbox``, ``self.center``) remain in pixels
        because the overlay renderer needs pixel coords.

        When image dimensions are missing or non-positive we fall back to
        emitting raw pixel values in the legacy ``normalized_01`` shape
        rather than producing a divide-by-zero — the backend should always
        supply them in practice, so this branch is defensive.
        """
        # Truncate all floats to 6 decimal places to keep the JSON that the
        # agent sees compact. Full Python-float precision (up to 17 digits)
        # bloats token counts in the LLM prompt without adding useful signal.
        PRECISION = 6

        dims_valid = (
            image_width is not None
            and image_height is not None
            and image_width > 0
            and image_height > 0
        )
        if not dims_valid:
            # Defensive fallback: legacy shape with raw pixels. Should only
            # trigger in tests / synthetic backends that skip dim reporting.
            return {
                "proposal_id": self.proposal_id,
                "mask_confidence": round(float(self.score), PRECISION),
                "bbox": self.bbox.to_dict(),
                "mask_area": int(self.mask_area),
                "area_ratio": round(float(self.area_ratio), PRECISION),
                "center": self.center.to_dict(),
            }

        if convention not in PERCEIVE_CONVENTIONS:
            raise ValueError(
                f"Unknown perceive bbox convention: {convention!r}. "
                f"Choose from {sorted(PERCEIVE_CONVENTIONS)}."
            )

        w_f = float(image_width)
        h_f = float(image_height)
        # Original-frame [0, 1] coords — the common substrate. All other
        # conventions are simple rescales of these into their target frame.
        bx1_01 = float(self.bbox.x1) / w_f
        by1_01 = float(self.bbox.y1) / h_f
        bx2_01 = bx1_01 + float(self.bbox.w) / w_f
        by2_01 = by1_01 + float(self.bbox.h) / h_f
        cx_01 = float(self.center.x) / w_f
        cy_01 = float(self.center.y) / h_f

        common: dict[str, Any] = {
            "proposal_id": self.proposal_id,
            "mask_confidence": round(float(self.score), PRECISION),
            "mask_area": int(self.mask_area),
            "area_ratio": round(float(self.area_ratio), PRECISION),
        }

        if convention == PERCEIVE_CONVENTION_NORMALIZED_01:
            # Keep the legacy xywh / {x,y} dict shape so existing agents and
            # the non-grounding path remain byte-identical to pre-patch.
            common["bbox"] = {
                "x1": round(bx1_01, PRECISION),
                "y1": round(by1_01, PRECISION),
                "w": round(float(self.bbox.w) / w_f, PRECISION),
                "h": round(float(self.bbox.h) / h_f, PRECISION),
            }
            common["center"] = {
                "x": round(cx_01, PRECISION),
                "y": round(cy_01, PRECISION),
            }
            return common

        # Grounding-native formats: emit xyxy ``bbox_2d`` + ``[x, y]`` center
        # as integers in the target frame, plus a ``bbox_convention`` tag so
        # the agent/eval can verify alignment.
        if convention == PERCEIVE_CONVENTION_NORMALIZED_1000:
            scale_w = 1000.0
            scale_h = 1000.0
        elif convention == PERCEIVE_CONVENTION_QWEN_PIXEL_RESIZED:
            rh, rw = _qwen_smart_resize(
                int(image_height), int(image_width),
                factor=smart_resize_factor,
            )
            scale_w = float(rw)
            scale_h = float(rh)
        else:  # PERCEIVE_CONVENTION_CLAUDE_PIXEL_RESIZED
            rh, rw = _claude_resize_dims(
                int(image_height), int(image_width),
                max_long_edge=claude_max_long_edge,
            )
            scale_w = float(rw)
            scale_h = float(rh)

        # Clamp + integerize so the agent sees the exact pixel frame its
        # native outputs use.
        x1 = int(round(max(0.0, min(1.0, bx1_01)) * scale_w))
        y1 = int(round(max(0.0, min(1.0, by1_01)) * scale_h))
        x2 = int(round(max(0.0, min(1.0, bx2_01)) * scale_w))
        y2 = int(round(max(0.0, min(1.0, by2_01)) * scale_h))
        cx = int(round(max(0.0, min(1.0, cx_01)) * scale_w))
        cy = int(round(max(0.0, min(1.0, cy_01)) * scale_h))

        common["bbox_2d"] = [x1, y1, x2, y2]
        common["center"] = [cx, cy]
        common["bbox_convention"] = convention
        return common


@dataclass
class RawPerception:
    proposals: list[RawProposal] = field(default_factory=list)
    image_width: int | None = None
    image_height: int | None = None
    backend_metadata: dict[str, Any] = field(default_factory=dict)


class PerceptionBackend(ABC):
    """Abstract interface for local proposal-generation backends."""

    @abstractmethod
    def infer(self, image_path: str | Path) -> RawPerception:
        """Generate raw query-free proposals for an image."""
