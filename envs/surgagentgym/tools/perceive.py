"""Proposal-first perceive tool and helper utilities."""

from __future__ import annotations

from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from surgagent.core.schema import ParameterSchema
from surgagent.toolbox.base import BaseTool, ToolResult
from surgagent.toolbox.perception_backend import RawPerception, RawProposal

COARSE_TOP_K = 10
FINE_TOP_K = 30
COARSE_MIN_AREA_RATIO = 0.005
COARSE_MAX_AREA_RATIO = 0.75
COARSE_MAX_BBOX_AREA_RATIO = 0.6
COARSE_MAX_BBOX_EXTENT_RATIO = 0.95
FINE_MIN_AREA_RATIO = 0.0005
SMALL_AREA_RATIO = 0.01
LARGE_AREA_RATIO = 0.05
EDGE_TOLERANCE_PX = 2.0

# ─── SoM-style overlay rendering parameters ─────────────────────────────
# Reference: Yang et al. (2023) "Set-of-Mark Prompting Unleashes
# Extraordinary Visual Grounding in GPT-4V" (arXiv:2310.11441).
# Defaults match the SoM official codebase
# (github.com/microsoft/SoM, task_adapter/utils/visualizer.py and demo_som.py).
# Tune per dataset if needed.
OVERLAY_MASK_ALPHA: float = 0.1           # tunable; SoM default is 0.1 (visualizer.py draw_binary_mask_with_number)
OVERLAY_BBOX_LINE_WIDTH: int = 2
OVERLAY_FONT_SIZE: int = 18
OVERLAY_MARK_TEXT_OFFSET: tuple[int, int] = (2, -6)  # SoM _draw_number_in_mask offset
OVERLAY_JPEG_QUALITY: int = 90

# Two intentional deviations from the SoM defaults, noted for reviewers:
#   (a) We always draw bbox outlines (SoM demo defaults anno_mode=['Mask','Mark'],
#       no box). bboxes provide an extra structural hint useful for surgical
#       scenes where masks can be noisy.
#   (b) We use a fixed surgical palette instead of SoM's random color_proposals.
#       Random colors make experiments harder to compare; we also avoid red
#       (blends into blood / tissue) and dark brown.
OVERLAY_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 255, 0),      # bright green
    (255, 255, 0),    # bright yellow
    (0, 255, 255),    # bright cyan
    (255, 0, 255),    # magenta
    (255, 128, 0),    # bright orange
    (128, 0, 255),    # purple
    (0, 128, 255),    # sky blue
    (255, 255, 255),  # white
    (128, 255, 0),    # yellow-green
    (0, 255, 128),    # blue-green
)


def filter_proposals(raw: RawPerception, granularity: str) -> list[RawProposal]:
    proposals = list(raw.proposals)
    if granularity == "coarse":
        filtered = [
            proposal
            for proposal in proposals
            if _keep_for_coarse(raw=raw, proposal=proposal)
        ]
        filtered.sort(
            key=_coarse_sort_key,
            reverse=True,
        )
        if not filtered:
            filtered = sorted(
                proposals,
                key=_coarse_sort_key,
                reverse=True,
            )
        return filtered[:COARSE_TOP_K]

    filtered = [
        proposal for proposal in proposals if proposal.area_ratio >= FINE_MIN_AREA_RATIO
    ]
    filtered.sort(
        key=lambda proposal: (proposal.score, proposal.area_ratio),
        reverse=True,
    )
    if not filtered:
        filtered = sorted(
            proposals,
            key=lambda proposal: (proposal.score, proposal.area_ratio),
            reverse=True,
        )
    return filtered[:FINE_TOP_K]


def _coarse_sort_key(proposal: RawProposal) -> tuple[float, float, float, int]:
    return (
        proposal.score * proposal.area_ratio,
        proposal.score,
        proposal.area_ratio,
        proposal.mask_area,
    )


def _keep_for_coarse(*, raw: RawPerception, proposal: RawProposal) -> bool:
    if not (COARSE_MIN_AREA_RATIO <= proposal.area_ratio <= COARSE_MAX_AREA_RATIO):
        return False
    if raw.image_width is None or raw.image_height is None:
        return True

    image_area = float(raw.image_width * raw.image_height)
    if image_area <= 0.0:
        return True

    bbox_area_ratio = (proposal.bbox.w * proposal.bbox.h) / image_area
    if bbox_area_ratio >= COARSE_MAX_BBOX_AREA_RATIO:
        return False

    bbox_width_ratio = proposal.bbox.w / float(raw.image_width)
    bbox_height_ratio = proposal.bbox.h / float(raw.image_height)
    touches_left = proposal.bbox.x1 <= EDGE_TOLERANCE_PX
    touches_top = proposal.bbox.y1 <= EDGE_TOLERANCE_PX
    touches_right = (proposal.bbox.x1 + proposal.bbox.w) >= (
        float(raw.image_width) - EDGE_TOLERANCE_PX
    )
    touches_bottom = (proposal.bbox.y1 + proposal.bbox.h) >= (
        float(raw.image_height) - EDGE_TOLERANCE_PX
    )
    edge_touch_count = sum((touches_left, touches_top, touches_right, touches_bottom))
    if edge_touch_count >= 2 and (
        bbox_width_ratio >= COARSE_MAX_BBOX_EXTENT_RATIO
        or bbox_height_ratio >= COARSE_MAX_BBOX_EXTENT_RATIO
    ):
        return False
    return True


def mean_proposal_score(proposals: list[RawProposal]) -> float:
    if not proposals:
        return 0.0
    return round(mean(proposal.score for proposal in proposals), 4)


def build_scene_description(
    proposals: list[RawProposal],
    *,
    image_width: int | None,
    image_height: int | None,
) -> str:
    if not proposals:
        return "No candidate regions were proposed."

    small = sum(proposal.area_ratio < SMALL_AREA_RATIO for proposal in proposals)
    large = sum(proposal.area_ratio >= LARGE_AREA_RATIO for proposal in proposals)
    medium = len(proposals) - small - large

    location_labels: list[str] = []
    for proposal in sorted(proposals, key=lambda item: item.score, reverse=True)[:2]:
        label = _location_label(
            proposal=proposal,
            image_width=image_width,
            image_height=image_height,
        )
        if label and label not in location_labels:
            location_labels.append(label)

    sentence = (
        f"Detected {len(proposals)} candidate region"
        f"{'' if len(proposals) == 1 else 's'}: "
        f"{small} small, {medium} medium, {large} large."
    )
    if location_labels:
        joined = " and ".join(location_labels)
        sentence += f" Highest-score proposals are near {joined}."
    return sentence


def _location_label(
    *,
    proposal: RawProposal,
    image_width: int | None,
    image_height: int | None,
) -> str | None:
    if not image_width or not image_height:
        return None
    x_ratio = proposal.center.x / float(image_width)
    y_ratio = proposal.center.y / float(image_height)

    horizontal = "left" if x_ratio < (1.0 / 3.0) else "center" if x_ratio < (2.0 / 3.0) else "right"
    vertical = "upper" if y_ratio < (1.0 / 3.0) else "middle" if y_ratio < (2.0 / 3.0) else "lower"

    if horizontal == "center" and vertical == "middle":
        return "center"
    if horizontal == "center":
        return f"{vertical}-center"
    if vertical == "middle":
        return f"center-{horizontal}"
    return f"{vertical}-{horizontal}"


def _find_mark_location(mask: np.ndarray) -> tuple[int, int]:
    """Return (x, y) of the pixel deepest inside the mask.

    Mirrors SoM official ``_draw_number_in_mask`` (visualizer.py:1332-1355):
    pad, L2 distance transform, argmax, pick the median when multiple pixels
    share the maximum distance. Using scipy's ``distance_transform_edt`` is
    numerically equivalent to ``cv2.distanceTransform(..., cv2.DIST_L2, 0)``
    on a binary mask; we avoid an extra cv2 dependency.
    """
    from scipy.ndimage import distance_transform_edt  # noqa: PLC0415

    if mask.size == 0 or not mask.any():
        return 0, 0
    padded = np.pad(mask.astype(np.uint8), ((1, 1), (1, 1)), mode="constant")
    dist = distance_transform_edt(padded)
    dist = dist[1:-1, 1:-1]
    max_dist = float(np.max(dist))
    coords_y, coords_x = np.where(dist == max_dist)
    # Pick the median index when several pixels tie (SoM does the same)
    mid = len(coords_x) // 2
    x = int(coords_x[mid]) + OVERLAY_MARK_TEXT_OFFSET[0]
    y = int(coords_y[mid]) + OVERLAY_MARK_TEXT_OFFSET[1]
    return x, y


def draw_proposal_overlay(
    image_path: str,
    proposals: list[RawProposal],
    output_jpg_path: Path,
) -> None:
    """Render an SoM-style annotated overlay for ``proposals`` on ``image_path``.

    Each proposal drawn as: alpha-blended mask (if available) + bbox outline +
    numeric mark (1, 2, 3, ...) at the mask's distance-transform deepest point.
    Masks are rendered in area-descending order so smaller masks stay visible
    on top (matches SoM's inference_sam_m2m_auto.py ordering).

    Numeric labels are assigned in the input order of ``proposals`` so they
    align with ``proposal_id`` in the returned JSON.

    Raises on any I/O or rendering failure — callers should convert the
    exception to a ``ToolResult(success=False, error=...)``.
    """
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    img = Image.open(image_path).convert("RGBA")
    width, height = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))

    # Render masks in area-descending order: large first, small on top.
    indexed = list(enumerate(proposals))
    indexed_by_area = sorted(
        indexed, key=lambda ip: ip[1].mask_area, reverse=True
    )
    for orig_idx, prop in indexed_by_area:
        color = OVERLAY_PALETTE[orig_idx % len(OVERLAY_PALETTE)]
        if prop.mask is not None and prop.mask.size > 0:
            mask_arr = np.asarray(prop.mask, dtype=bool)
            if mask_arr.shape[:2] == (height, width):
                rgba = np.zeros((*mask_arr.shape, 4), dtype=np.uint8)
                rgba[mask_arr, 0] = color[0]
                rgba[mask_arr, 1] = color[1]
                rgba[mask_arr, 2] = color[2]
                rgba[mask_arr, 3] = int(255 * OVERLAY_MASK_ALPHA)
                layer = Image.fromarray(rgba, mode="RGBA")
                overlay = Image.alpha_composite(overlay, layer)

    # Composite masks onto the original, then switch to RGB for annotations.
    composed = Image.alpha_composite(img, overlay).convert("RGB")
    draw = ImageDraw.Draw(composed)

    # Bbox outlines (intentional deviation from SoM demo default).
    for orig_idx, prop in enumerate(proposals):
        color = OVERLAY_PALETTE[orig_idx % len(OVERLAY_PALETTE)]
        x1 = max(0.0, float(prop.bbox.x1))
        y1 = max(0.0, float(prop.bbox.y1))
        x2 = min(float(width), x1 + float(prop.bbox.w))
        y2 = min(float(height), y1 + float(prop.bbox.h))
        if x2 > x1 and y2 > y1:
            draw.rectangle(
                [x1, y1, x2, y2],
                outline=color,
                width=OVERLAY_BBOX_LINE_WIDTH,
            )

    # Numeric marks: white text at each mask's deepest interior point.
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=OVERLAY_FONT_SIZE)
    except (OSError, IOError):
        font = ImageFont.load_default()

    for orig_idx, prop in enumerate(proposals):
        label = str(orig_idx + 1)
        if prop.mask is not None and prop.mask.size > 0:
            mask_arr = np.asarray(prop.mask, dtype=bool)
            if mask_arr.shape[:2] == (height, width):
                x, y = _find_mark_location(mask_arr)
            else:
                x = int(prop.bbox.x1 + prop.bbox.w / 2)
                y = int(prop.bbox.y1 + prop.bbox.h / 2)
        else:
            x = int(prop.bbox.x1 + prop.bbox.w / 2)
            y = int(prop.bbox.y1 + prop.bbox.h / 2)
        # Clamp so the digit stays on canvas.
        x = max(2, min(width - OVERLAY_FONT_SIZE, x))
        y = max(2, min(height - OVERLAY_FONT_SIZE, y))
        # SoM uses pure white text (`lighter_color = [1,1,1]`).
        draw.text((x, y), label, fill=(255, 255, 255), font=font)

    output_jpg_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(output_jpg_path, "JPEG", quality=OVERLAY_JPEG_QUALITY)


class PerceiveTool(BaseTool):
    """Generate query-free visual proposals for the current frame."""

    name = "perceive"
    description = (
        "Generate query-free candidate regions for the current frame. When "
        "at least one proposal is produced, an annotated overlay image is "
        "attached to the same observation as this tool's JSON output "
        "(visible immediately, no next-turn delay) alongside the original "
        "frame — each proposal is drawn as a semi-transparent colored mask "
        "plus a bbox outline, and labeled with a number 1/2/3/... matching "
        "the proposal_id in the returned JSON. If proposal_count == 0, only "
        "the JSON result is returned (no overlay is attached, and no "
        "`annotated_image` field is present in the output). Past perceive "
        "overlays from earlier turns remain available in your observation. "
        "Use the visual overlay and the JSON together to reason about "
        "regions. Use 'coarse' for a compact summary and 'fine' for denser "
        "proposal coverage. "
        "Output boundary: perceive() returns geometric region proposals only "
        "— bbox, mask, area_ratio, score, a numeric proposal_id. It does "
        "NOT return semantic labels (no instrument / verb / target / anatomy "
        "/ phase names). To identify what each numbered region is, interpret "
        "the overlay and original frame visually yourself; calling perceive "
        "again will not yield labels. In most cases, use perceive once before "
        "submitting. Use a second perceive call only when the previous "
        "perceive result is clearly insufficient and finer evidence is needed. "
        "Proposals come from a class-agnostic segmentation backend and can "
        "be wrong or over-inclusive. Treat them as hints, not answers: if "
        "none matches the task constraints, refine the bbox yourself or "
        "ignore proposals and use the image directly. "
        "perceive() is deterministic for a given (frame, granularity) pair: "
        "calling it again with identical parameters returns exactly the same "
        "proposals and the same overlay image. Repeated perceive calls on the "
        "same frame rarely add useful new information, and calling perceive "
        "again with the same frame and granularity is usually a bad choice. "
        "To get different proposals, switch granularity between 'coarse' and "
        "'fine', or pass a different frame; otherwise use the information you "
        "already have and submit."
    )
    # ``frame`` type is ``any`` so StepEngine's ``validate_params`` skips
    # runtime type checking. The actual accepted shape is task-dependent:
    # * single-image tasks: string ("current" or a path), via this default
    #   schema;
    # * multi-frame tasks: integer in [0, N-1], enforced by the contract's
    #   task-aware ``params_schema_override`` rendered in ``tool_schema``.
    # Declaring ``type="string"`` here would cause the engine to reject any
    # integer frame (the multi-frame path) before PerceiveTool.execute runs,
    # leaving the agent to retry until the force-submit window kicks in.
    # Mirrors the same workaround used by SubmitTool.answer.
    parameters = [
        ParameterSchema(
            name="frame",
            type="any",
            description=(
                "Frame source. Use 'current' for the current primary image, "
                "or pass an image path. Multi-frame tasks override this to "
                "an integer index via params_schema_override."
            ),
            required=False,
            default="current",
        ),
        ParameterSchema(
            name="granularity",
            type="string",
            description="Proposal density mode.",
            required=False,
            default="coarse",
            enum=["coarse", "fine"],
        ),
    ]

    # Usage-pattern suffixes appended to the static description by
    # ``tool_schema`` based on whether the current task is single-image or
    # multi-frame. Having the trajectory examples live here (instead of in
    # BaseAgent.DEFAULT_SYSTEM_PROMPT) lets them be task-aware: the agent
    # receives the concrete call shape that matches the active schema, and
    # the bad-trajectory warnings are tailored to the failure modes actually
    # observed for each task type.

    # Appended for single-image tasks. ``frame="current"`` is the valid form
    # when PerceiveTool's default string schema is in effect.
    _SINGLEIMAGE_USAGE_SUFFIX = (
        "\n\nTool-use trajectory examples (single-image task):\n"
        "Bad example 1 — do NOT do this:\n"
        "Step 1: perceive(frame=\"current\", granularity=\"coarse\")\n"
        "Step 2: perceive(frame=\"current\", granularity=\"coarse\")\n"
        "Why bad: this repeats the same perceive call with the same frame and "
        "granularity, which usually returns the same evidence and should not be "
        "done.\n"
        "Bad example 2 — do NOT do this:\n"
        "Step 1: perceive(frame=\"current\", granularity=\"fine\")\n"
        "Step 2: perceive(frame=\"current\", granularity=\"fine\")\n"
        "Why bad: repeating perceive with the same frame and granularity is "
        "redundant and should not be done.\n"
        "Bad example 3 — do NOT do this:\n"
        "Step 1: perceive(frame=\"current\", granularity=\"coarse\")\n"
        "Step 2: perceive(frame=\"current\", granularity=\"fine\")\n"
        "Step 3: perceive(frame=\"current\", granularity=\"fine\")\n"
        "Why bad: after step 2 you have already used 2 of 2 perceive calls — "
        "the 3rd call exceeds the hard 2-perceive budget and perceive will be "
        "disabled. Use any remaining tools (retrieve if available) or submit "
        "your best answer. The 3rd call also repeats step 2's "
        "(frame, granularity), so it adds no new evidence either way.\n"
        "Good example 1:\n"
        "Step 1: perceive(frame=\"current\", granularity=\"coarse\")\n"
        "Step 2: submit(answer=...)\n"
        "Why good: the agent gathers evidence once, then submits when the "
        "evidence is sufficient.\n"
        "Good example 2:\n"
        "Step 1: perceive(frame=\"current\", granularity=\"coarse\")\n"
        "Step 2: perceive(frame=\"current\", granularity=\"fine\")\n"
        "Step 3: submit(answer=...)\n"
        "Why good: the agent uses a second perceive call only when finer "
        "evidence is clearly needed, then submits.\n\n"
        "HARD BUDGET: call perceive AT MOST 2 times in this task."
    )

    # Appended for multi-frame tasks. ``frame`` is an integer index aligned to
    # the agent's visual window (0..N-1). Bad examples target the actual
    # failure modes observed in debug runs — greedy sequential scans that
    # burn the step budget, and same-frame repeats that are deterministic.
    _MULTIFRAME_USAGE_SUFFIX = (
        " This is a multi-frame task: perceive() processes ONE frame per call. "
        "Pass `frame` as an integer index (0..N-1) aligned to your visual "
        "window — frame 0 is the first image you see, frame N-1 is the last. "
        "To cover multiple frames, call perceive again on a different frame "
        "index in subsequent steps."
        "\n\nTool-use trajectory examples (multi-frame task):\n"
        "Bad example 1 — do NOT do this (the WORST pattern):\n"
        "Step 1: perceive(frame=5, granularity=\"coarse\")\n"
        "Step 2: perceive(frame=5, granularity=\"coarse\")\n"
        "Why bad: identical (frame, granularity) pair is fully deterministic — "
        "perceive returns bit-for-bit identical proposals and overlay. Zero "
        "new evidence. NEVER repeat the same (frame, granularity) pair — this "
        "is the single worst mistake, regardless of budget.\n"
        "Bad example 2 — do NOT do this:\n"
        "Step 1: perceive(frame=5, granularity=\"coarse\")\n"
        "Step 2: perceive(frame=5, granularity=\"fine\")\n"
        "Step 3: perceive(frame=5, granularity=\"fine\")\n"
        "Why bad: step 3 repeats step 2's (frame=5, fine) — same "
        "deterministic duplication as bad example 1. Once you have coarse + "
        "fine for a frame, switch to a different frame, use any remaining "
        "tools (retrieve if available), or submit your best answer.\n"
        "Bad example 3 — do NOT do this:\n"
        "Step 1: perceive(frame=0, granularity=\"coarse\")\n"
        "Step 2: perceive(frame=1, granularity=\"coarse\")\n"
        "Step 3: perceive(frame=2, granularity=\"coarse\")\n"
        "Step 4: perceive(frame=3, granularity=\"coarse\")\n"
        "Why bad: each call IS on a different frame so each returns real new "
        "evidence, BUT the 4th call exceeds the hard 3-perceive budget — "
        "perceive will be disabled. Use any remaining tools (retrieve if "
        "available) or submit your best answer. Also, adjacent frames are "
        "nearly identical — prefer sparse sampling (start/mid/end) over "
        "dense sequential scanning.\n"
        "Good example 1:\n"
        "Step 1: perceive(frame=N//2, granularity=\"coarse\")\n"
        "Step 2: submit(answer=...)\n"
        "Why good: for tasks with a single pivotal moment (e.g. "
        "cvs_assessment), a single perceive on the middle frame often gives "
        "enough evidence. Uses 1 of 3 budget.\n"
        "Good example 2:\n"
        "Step 1: perceive(frame=0, granularity=\"coarse\")\n"
        "Step 2: perceive(frame=N//2, granularity=\"coarse\")\n"
        "Step 3: perceive(frame=N-1, granularity=\"coarse\")\n"
        "Step 4: submit(answer=...)\n"
        "Why good: three different frames sampled sparsely across the "
        "interval (start / mid / end). Uses 3 of 3 budget exactly, then "
        "submits.\n"
        "Good example 3:\n"
        "Step 1: perceive(frame=N//2, granularity=\"coarse\")\n"
        "Step 2: perceive(frame=N//2, granularity=\"fine\")\n"
        "Step 3: submit(answer=...)\n"
        "Why good: two DIFFERENT (frame, granularity) pairs on the same "
        "pivotal frame — coarse gives overview, fine gives denser proposal "
        "coverage. Each pair is unique. Uses 2 of 3 budget.\n\n"
        "HARD BUDGET: call perceive AT MOST 3 times in this task."
    )

    def __init__(self, env: Any) -> None:
        super().__init__(knowledge_base=None)
        self._env = env

    @property
    def tool_schema(self):  # type: ignore[override]
        # No explicit coordinate-system sentence: each proposal carries the
        # numeric bbox (and, when a grounding contract is active, a
        # ``bbox_convention`` field) — the model can read the shape of the
        # data and align with its own native output frame on its own. Adding
        # a prose description here risks contradicting the task template
        # ("paste directly" vs "treat as hints") and bloats ctx.
        ts = super().tool_schema
        # Detect task type. Bail to base schema if the env doesn't expose the
        # multi-frame hook (e.g. unit tests mock the env).
        if self._env is None or not getattr(self._env, "_is_multiframe_task", None):
            ts.description = self.description + self._SINGLEIMAGE_USAGE_SUFFIX
            return ts
        try:
            is_multi = self._env._is_multiframe_task()
        except Exception:  # noqa: BLE001
            ts.description = self.description + self._SINGLEIMAGE_USAGE_SUFFIX
            return ts
        if not is_multi:
            ts.description = self.description + self._SINGLEIMAGE_USAGE_SUFFIX
            return ts

        n_visual = self._env._visual_frame_total()
        if n_visual <= 0:
            ts.description = self.description + self._SINGLEIMAGE_USAGE_SUFFIX
            return ts
        default_idx = n_visual // 2
        max_idx = max(0, n_visual - 1)
        ts.description = self.description + self._MULTIFRAME_USAGE_SUFFIX
        ts.params_schema_override = {
            "type": "object",
            "properties": {
                "frame": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": max_idx,
                    "default": default_idx,
                    "description": (
                        f"Which frame to perceive (0..{max_idx}). Index "
                        "matches your visual window order: 0 = first frame "
                        f"you see, {max_idx} = last."
                    ),
                },
                "granularity": {
                    "type": "string",
                    "enum": ["coarse", "fine"],
                    "default": "coarse",
                    "description": "Proposal density mode.",
                },
            },
            "required": [],
            "additionalProperties": False,
        }
        return ts

    def execute(
        self,
        frame: Any = "current",
        granularity: str = "coarse",
    ) -> ToolResult:
        return self._env._run_perceive(frame=frame, granularity=granularity)
