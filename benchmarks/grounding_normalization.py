"""Eval-time normalisation for Qwen-family native grounding predictions.

The Qwen-VL family ships (at least) two bounding-box coordinate
conventions, split across model releases:

* ``qwen_normalized_1000`` — coordinates are normalised to the Qwen-VL
  v1 [0, 1000] frame regardless of input image size. Empirically the
  convention of **Qwen3-VL-8B-Thinking**: on a 120-sample
  cholect50/tool_localization sweep (2026-04-22) both X and Y maxed out
  near 1000 (998 / 995) despite images being resized to 840×476 —
  impossible under a pixel-resized convention. We treat the rest of
  Qwen3-VL (Instruct 8B/32B) as provisionally using this convention
  too, pending empirical verification.
* ``qwen_pixel_resized`` — absolute pixel coordinates of the
  ``smart_resize``-processed image. The Qwen2.5-VL technical report
  (arXiv:2502.13923) states this explicitly: "Unlike traditional
  approaches that normalize coordinates, our model directly uses the
  actual dimensions of the input image to represent bounding boxes,
  points, and other spatial features." HF maintainers clarified
  "resized image's absolute pixels", not the original. Factor = 28
  for Qwen2.5-VL (patch_size 14 × merge_size 2); Qwen3-VL uses
  factor 32 if it ever switches to this convention.

GT for ``cholect50/tool_localization`` is ``{instrument, x1, y1, w, h}``
with all four fields in ``[0, 1]`` relative to the original image.
Both Qwen conventions can be mapped to that shape:

* From [0, 1000]: divide each coord by 1000, convert xyxy → xywh.
* From pixel_resized: divide each coord by the corresponding
  ``smart_resize`` dimension (needs image read), convert xyxy → xywh.

Detection happens via ``metadata.agent_config.bbox_convention``, set by
``scripts.run_batch._normalize_contract_label`` from the active
contract's ``COORD_CONVENTION`` class attribute.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PIL import Image


# ---------------------------------------------------------------------------
# Convention markers (stamped into ``metadata.agent_config.bbox_convention``)
# ---------------------------------------------------------------------------

QWEN_NORMALIZED_1000 = "qwen_normalized_1000"   # Qwen-VL v1/v2, Qwen3-VL
QWEN_PIXEL_RESIZED = "qwen_pixel_resized"       # Qwen2.5-VL
INTERNVL_NORMALIZED_1000 = "internvl_normalized_1000"  # InternVL2.x / 3.x
CLAUDE_PIXEL_RESIZED = "claude_pixel_resized"   # Claude Haiku 4.5 / Sonnet 4.6 / Opus 4.7

# Backwards compatibility: the first Thinking runs were stamped with the
# old label ``"qwen_pixel_resized"`` before we realised they were actually
# emitting in the [0, 1000] frame. Eval silently aliases the old label to
# the new one so those artifacts keep working, but new runs should use
# ``QWEN_NORMALIZED_1000`` directly. The alias is visible in
# ``KNOWN_GROUNDING_CONVENTIONS`` and checked by ``record_has_qwen_convention``.
_LEGACY_THINKING_LABEL = "qwen_pixel_resized_legacy_thinking"

KNOWN_GROUNDING_CONVENTIONS: set[str] = {
    QWEN_NORMALIZED_1000,
    QWEN_PIXEL_RESIZED,
    INTERNVL_NORMALIZED_1000,
    CLAUDE_PIXEL_RESIZED,
    _LEGACY_THINKING_LABEL,
}

# Back-compat alias — earlier modules imported ``KNOWN_QWEN_CONVENTIONS``.
KNOWN_QWEN_CONVENTIONS = KNOWN_GROUNDING_CONVENTIONS

# Qwen-VL v1/v2 and Qwen3-VL output coordinates on this frame.
QWEN_COORD_RANGE = 1000.0

# Default smart_resize constants used when the active contract does not
# supply its own. Matches the Qwen2/2.5-VL processor defaults
# (patch_size 14 × merge_size 2 = 28; min 56×56; max 28*28*1280 pixels).
_SMART_RESIZE_DEFAULT_FACTOR = 28
_SMART_RESIZE_DEFAULT_MIN_PIXELS = _SMART_RESIZE_DEFAULT_FACTOR * _SMART_RESIZE_DEFAULT_FACTOR * 4
_SMART_RESIZE_DEFAULT_MAX_PIXELS = _SMART_RESIZE_DEFAULT_FACTOR * _SMART_RESIZE_DEFAULT_FACTOR * 1280


try:
    from qwen_vl_utils import smart_resize as _official_smart_resize
except ImportError:  # pragma: no cover — fallback path
    _official_smart_resize = None


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = _SMART_RESIZE_DEFAULT_FACTOR,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> tuple[int, int]:
    """Qwen-VL family ``smart_resize`` — returns ``(resized_h, resized_w)``.

    Delegates to ``qwen_vl_utils.smart_resize`` when the package is
    installed (the canonical implementation vLLM's Qwen2VLImageProcessor
    also calls under the hood). Falls back to an inline factor-snap +
    min/max-pixels clamp that mirrors the reference implementation, so
    eval can still run in environments without ``qwen_vl_utils``.

    Both axes are snapped to multiples of ``factor`` (28 for Qwen2/2.5-VL,
    32 for Qwen3-VL); the product is clamped between ``min_pixels`` and
    ``max_pixels``. When either bound is omitted we use the Qwen2/2.5-VL
    defaults (``min = factor² · 4``, ``max = factor² · 1280``); callers
    processing Qwen3-VL outputs should pass ``factor=32``.
    """
    if min_pixels is None:
        min_pixels = factor * factor * 4
    if max_pixels is None:
        max_pixels = factor * factor * 1280
    if _official_smart_resize is not None:
        rh, rw = _official_smart_resize(
            height, width,
            factor=factor, min_pixels=min_pixels, max_pixels=max_pixels,
        )
        return int(rh), int(rw)

    # Inline fallback — exact copy of the qwen_vl_utils algorithm.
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


# ---------------------------------------------------------------------------
# Claude-specific preprocessing — per Anthropic's official vision docs
# ---------------------------------------------------------------------------
#
# Anthropic documents the exact resize/pad pipeline Claude applies before the
# model sees an image (platform.claude.com/docs/build-with-claude/vision):
#
#   > "Claude Opus 4.7: at most 2576 pixels on the long edge."
#   > "For other models [Haiku 4.5 / Sonnet 4.6]: at most 1568 pixels on
#      the long edge."
#   > "Images are padded on the bottom and right corners to a multiple of
#      28 pixels."
#   > "Coordinates will be expressed with respect to the resized/padded image
#      and will need to be rescaled/translated accordingly client-side."
#
# The algorithm:
#   1. Scale the image so the longer edge equals ``max_long_edge`` (only
#      downscale — never upscale).
#   2. Pad the bottom/right to multiples of ``pad_multiple`` (28).
#   3. The model sees a canvas of size ``(padded_h, padded_w)`` with the
#      actual image pixels in the top-left ``(resized_h, resized_w)`` block.
#
# Coordinate normalisation: Claude's box coordinates end inside the image
# content (not the padded region), so we divide by the **resized** (not
# padded) dimensions to get ``[0, 1]`` relative to the original image.

# Max long edge per Claude tier. Defaults to the Haiku/Sonnet value since
# those are the targets in our paper sweep; ``AnthropicGroundingContract``
# can override via the contract's ``CLAUDE_MAX_LONG_EDGE`` class attribute
# if an Opus 4.7 run is added later.
_CLAUDE_DEFAULT_MAX_LONG_EDGE = 1568
_CLAUDE_PAD_MULTIPLE = 28


def claude_resize_dims(
    height: int,
    width: int,
    *,
    max_long_edge: int = _CLAUDE_DEFAULT_MAX_LONG_EDGE,
    pad_multiple: int = _CLAUDE_PAD_MULTIPLE,
) -> tuple[int, int, int, int]:
    """Return ``(resized_h, resized_w, padded_h, padded_w)`` for Claude.

    Mirrors Anthropic's documented image pipeline. ``resized_*`` is the
    image-content region inside the padded canvas; the model emits
    coordinates in ``[0, padded_*]`` but actual detections stay within
    ``[0, resized_*]`` so we normalize by ``resized_*`` to recover
    ``[0, 1]`` relative to the original image.
    """
    longest = max(height, width)
    scale = 1.0 if longest <= max_long_edge else max_long_edge / float(longest)
    resized_h = int(round(height * scale))
    resized_w = int(round(width * scale))
    padded_h = (
        (resized_h + pad_multiple - 1) // pad_multiple
    ) * pad_multiple
    padded_w = (
        (resized_w + pad_multiple - 1) // pad_multiple
    ) * pad_multiple
    return resized_h, resized_w, padded_h, padded_w


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _coerce_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_qwen_boxes(raw: Any) -> list[dict] | None:
    """Accept the prediction as list/dict/JSON-string; return a list of dicts."""
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return None
    else:
        payload = raw
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        return None
    return [b for b in payload if isinstance(b, dict)]


def _looks_like_grounding_prediction(raw: Any) -> bool:
    """Sniff test: does the prediction look like Qwen grounding output?

    In a dataset-wide sweep ``QwenGroundingContract`` falls back to
    DirectAnswer for non-localization tasks (phase_recognition returns
    ``"preparation"``, tool_detection returns ``["grasper", "hook"]``,
    etc.). Those records get stamped with the same run-level
    ``bbox_convention`` flag as the grounding ones, so the eval-time
    rewriter needs an additional per-record check to avoid clobbering
    them with an empty ``[]``. Accept:

    * plain ``"[]"`` / ``[]`` (empty literal — valid "no instrument
      visible" grounding answer), or
    * non-empty JSON array whose every item is a dict that includes
      ``bbox_2d`` — Qwen's native shape.

    Reject label-list / string predictions (``["grasper", "hook"]``,
    ``"preparation"``) even though they parse as JSON, because neither
    carries a ``bbox_2d`` key.
    """
    # Explicit empty-list guard — must test BEFORE going through the
    # box-dict filter, which would also return ``[]`` for label lists.
    if raw is None:
        return False
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped in ("[]", ""):
            return True
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return False
    else:
        parsed = raw
    if isinstance(parsed, list) and len(parsed) == 0:
        return True
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return False
    # Every item must be a dict carrying bbox_2d — rejects label lists
    # like ``["grasper", "hook"]``.
    return len(parsed) > 0 and all(
        isinstance(b, dict) and "bbox_2d" in b for b in parsed
    )


def _pack_box(
    instrument: str,
    nx1: float, ny1: float, nx2: float, ny2: float,
) -> dict | None:
    # Defensive clamp + sort to [0, 1].
    nx1, nx2 = sorted((max(0.0, min(1.0, nx1)), max(0.0, min(1.0, nx2))))
    ny1, ny2 = sorted((max(0.0, min(1.0, ny1)), max(0.0, min(1.0, ny2))))
    w = nx2 - nx1
    h = ny2 - ny1
    if w <= 0.0 or h <= 0.0:
        return None
    return {
        "instrument": instrument,
        "x1": round(nx1, 6),
        "y1": round(ny1, 6),
        "w": round(w, 6),
        "h": round(h, 6),
    }


# ---------------------------------------------------------------------------
# Two per-convention normalisers
# ---------------------------------------------------------------------------

def _normalize_from_1000(prediction: Any) -> list[dict]:
    """Convert Qwen [0, 1000]-frame ``[{bbox_2d, label}]`` → GT xywh in [0,1]."""
    boxes = _parse_qwen_boxes(prediction)
    if boxes is None:
        return []
    out: list[dict] = []
    for item in boxes:
        bbox = item.get("bbox_2d")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        vals = [_coerce_float(v) for v in bbox]
        if any(v is None for v in vals):
            continue
        x1, y1, x2, y2 = (v / QWEN_COORD_RANGE for v in vals)
        label_raw = item.get("label")
        instrument = str(label_raw).strip() if isinstance(label_raw, str) else ""
        packed = _pack_box(instrument, x1, y1, x2, y2)
        if packed is not None:
            out.append(packed)
    return out


def _normalize_from_claude_pixel_resized(
    prediction: Any,
    *,
    image_path: Path,
    max_long_edge: int = _CLAUDE_DEFAULT_MAX_LONG_EDGE,
) -> list[dict]:
    """Convert Claude pixel-resized ``[{bbox_2d, label}]`` → GT xywh in [0,1].

    Uses Anthropic's documented resize/pad rule (``claude_resize_dims``):
    coordinates are in the padded-canvas pixel frame but actual image
    content occupies only the top-left ``(resized_h, resized_w)`` region,
    so we divide by ``resized_*`` (not ``padded_*``) to get ``[0, 1]``
    relative to the original image.
    """
    boxes = _parse_qwen_boxes(prediction)
    if boxes is None:
        return []
    with Image.open(image_path) as im:
        orig_w, orig_h = im.size
    resized_h, resized_w, _padded_h, _padded_w = claude_resize_dims(
        orig_h, orig_w, max_long_edge=max_long_edge,
    )
    if resized_w <= 0 or resized_h <= 0:
        return []
    out: list[dict] = []
    for item in boxes:
        bbox = item.get("bbox_2d")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        vals = [_coerce_float(v) for v in bbox]
        if any(v is None for v in vals):
            continue
        x1, y1, x2, y2 = vals
        nx1, nx2 = x1 / resized_w, x2 / resized_w
        ny1, ny2 = y1 / resized_h, y2 / resized_h
        label_raw = item.get("label")
        instrument = str(label_raw).strip() if isinstance(label_raw, str) else ""
        packed = _pack_box(instrument, nx1, ny1, nx2, ny2)
        if packed is not None:
            out.append(packed)
    return out


def _normalize_from_pixel_resized(
    prediction: Any,
    *,
    image_path: Path,
    factor: int,
) -> list[dict]:
    """Convert Qwen pixel-resized ``[{bbox_2d, label}]`` → GT xywh in [0,1].

    Opens the image to read ``(orig_w, orig_h)``, computes ``smart_resize``
    using the contract-supplied ``factor`` (28 for Qwen2.5-VL, 32 for
    Qwen3-VL if that switches conventions), then divides each coordinate
    by the corresponding resized dimension.
    """
    boxes = _parse_qwen_boxes(prediction)
    if boxes is None:
        return []
    with Image.open(image_path) as im:
        orig_w, orig_h = im.size
    resized_h, resized_w = smart_resize(orig_h, orig_w, factor=factor)
    if resized_w <= 0 or resized_h <= 0:
        return []
    out: list[dict] = []
    for item in boxes:
        bbox = item.get("bbox_2d")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        vals = [_coerce_float(v) for v in bbox]
        if any(v is None for v in vals):
            continue
        x1, y1, x2, y2 = vals
        nx1, nx2 = x1 / resized_w, x2 / resized_w
        ny1, ny2 = y1 / resized_h, y2 / resized_h
        label_raw = item.get("label")
        instrument = str(label_raw).strip() if isinstance(label_raw, str) else ""
        packed = _pack_box(instrument, nx1, ny1, nx2, ny2)
        if packed is not None:
            out.append(packed)
    return out


# ---------------------------------------------------------------------------
# Public convention-dispatcher API (used by contracts + eval)
# ---------------------------------------------------------------------------

def normalize_qwen_bbox_prediction(
    prediction: Any,
    *,
    convention: str = QWEN_NORMALIZED_1000,
    image_path: Path | None = None,
    factor: int = _SMART_RESIZE_DEFAULT_FACTOR,
) -> list[dict]:
    """Dispatch to the right per-convention normaliser.

    Defaulting to ``QWEN_NORMALIZED_1000`` preserves the behaviour of
    the first Qwen3-VL-Thinking runs and keeps the function safe to call
    without any extra arguments on records that were produced on the
    [0, 1000] path.
    """
    if convention in (
        QWEN_NORMALIZED_1000,
        INTERNVL_NORMALIZED_1000,
        _LEGACY_THINKING_LABEL,
    ):
        return _normalize_from_1000(prediction)
    if convention == QWEN_PIXEL_RESIZED:
        if image_path is None:
            return []
        return _normalize_from_pixel_resized(
            prediction, image_path=image_path, factor=factor,
        )
    if convention == CLAUDE_PIXEL_RESIZED:
        if image_path is None:
            return []
        return _normalize_from_claude_pixel_resized(
            prediction, image_path=image_path,
        )
    return []


# ---------------------------------------------------------------------------
# Record-level helpers (used from ``benchmarks.surgknow_bench.evaluate``)
# ---------------------------------------------------------------------------

def build_task_media_index(tasks: list[Any]) -> dict[str, str]:
    """``task_id -> absolute primary-image path`` map for eval-time lookup."""
    out: dict[str, str] = {}
    for t in tasks:
        task_id = getattr(t, "id", None)
        data = getattr(t, "data", None)
        if not isinstance(data, dict):
            continue
        if not isinstance(task_id, str):
            continue
        media = data.get("media") or []
        if not isinstance(media, list):
            continue
        for item in media:
            if not isinstance(item, dict):
                continue
            if item.get("kind") != "image":
                continue
            if item.get("role") != "primary":
                continue
            raw_path = item.get("path") or item.get("url")
            if isinstance(raw_path, str) and raw_path.strip():
                out[task_id] = raw_path.strip()
                break
    return out


def record_has_qwen_convention(record: Any) -> bool:
    """True iff the record was produced by a Qwen grounding contract.

    Accepts both ``dict`` records (legacy test fixtures) and
    :class:`~surgagent.core.schema.EpisodeRecord` instances (the real
    eval path). Both expose ``.get("metadata")``.
    """
    getter = getattr(record, "get", None)
    if not callable(getter):
        return False
    md = getter("metadata") or {}
    if not isinstance(md, dict):
        return False
    agent_config = md.get("agent_config") or {}
    if not isinstance(agent_config, dict):
        return False
    return agent_config.get("bbox_convention") in KNOWN_GROUNDING_CONVENTIONS


def _convention_of_record(record: Any) -> str | None:
    getter = getattr(record, "get", None)
    if not callable(getter):
        return None
    md = getter("metadata") or {}
    if not isinstance(md, dict):
        return None
    agent_config = md.get("agent_config") or {}
    if not isinstance(agent_config, dict):
        return None
    value = agent_config.get("bbox_convention")
    if value in KNOWN_GROUNDING_CONVENTIONS:
        return value if value != _LEGACY_THINKING_LABEL else QWEN_NORMALIZED_1000
    return None


def _smart_resize_factor_of_record(record: Any) -> int:
    """Factor to feed into ``smart_resize`` for a pixel-resized record.

    Stamped by the contract into ``metadata.agent_config.bbox_smart_resize_factor``
    at rollout time; falls back to the Qwen2/2.5-VL default when absent.
    """
    getter = getattr(record, "get", None)
    if not callable(getter):
        return _SMART_RESIZE_DEFAULT_FACTOR
    md = getter("metadata") or {}
    if not isinstance(md, dict):
        return _SMART_RESIZE_DEFAULT_FACTOR
    agent_config = md.get("agent_config") or {}
    if not isinstance(agent_config, dict):
        return _SMART_RESIZE_DEFAULT_FACTOR
    raw = agent_config.get("bbox_smart_resize_factor")
    try:
        factor = int(raw) if raw is not None else _SMART_RESIZE_DEFAULT_FACTOR
    except (TypeError, ValueError):
        factor = _SMART_RESIZE_DEFAULT_FACTOR
    return max(1, factor)


def rewrite_predictions_for_qwen_grounding(
    records: list[Any],
    *,
    task_media_index: dict[str, str] | None = None,
    data_path: Path | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> int:
    """Overwrite ``metadata.prediction`` on Qwen-grounding records in-place.

    Records without a known ``bbox_convention`` flag are left untouched.
    ``task_media_index`` is required for the pixel-resized path (image
    I/O) but unused for the [0, 1000] path; ``data_path`` is used to
    turn relative media paths into absolute ones before opening.
    """
    if diagnostics is None:
        diagnostics = {}

    def _bump(key: str, amount: int = 1) -> None:
        diagnostics[key] = int(diagnostics.get(key, 0)) + amount

    def _bump_convention(prefix: str, convention: str, amount: int = 1) -> None:
        per_conv = diagnostics.setdefault(prefix, {})
        if isinstance(per_conv, dict):
            per_conv[convention] = int(per_conv.get(convention, 0)) + amount

    rewritten = 0
    for record in records:
        convention = _convention_of_record(record)
        if convention is None:
            continue
        _bump("records_with_convention")
        _bump_convention("records_with_convention_by_convention", convention)
        md = record.get("metadata") or {}
        prediction = md.get("prediction")
        if prediction is None:
            _bump("missing_prediction")
            _bump_convention("missing_prediction_by_convention", convention)
            continue
        # Dataset-wide sweeps route non-localisation tasks through the
        # DirectAnswer fallback inside ``QwenGroundingContract``; those
        # records still carry the run-level ``bbox_convention`` flag but
        # their predictions are plain strings / label lists / rubric
        # dicts, not ``{bbox_2d, label}`` JSON. Skip them so the
        # normaliser doesn't overwrite a valid DirectAnswer prediction
        # with ``[]``.
        if not _looks_like_grounding_prediction(prediction):
            _bump("non_grounding_predictions")
            _bump_convention("non_grounding_predictions_by_convention", convention)
            continue

        image_path: Path | None = None
        needs_image = convention in (QWEN_PIXEL_RESIZED, CLAUDE_PIXEL_RESIZED)
        _bump("grounding_candidates")
        _bump_convention("grounding_candidates_by_convention", convention)
        if needs_image and task_media_index:
            rel_path = task_media_index.get(record.get("task_id") or "")
            if rel_path:
                image_path = Path(rel_path)
                if not image_path.is_absolute() and data_path is not None:
                    image_path = Path(data_path) / image_path
                if not image_path.is_file():
                    image_path = None
        if needs_image and image_path is None:
            # Can't normalise a pixel-resized record without the image —
            # leave the raw prediction in place so the downstream metric
            # sees it and scores 0, which is more honest than silently
            # dropping the record.
            _bump("missing_image_path")
            _bump_convention("missing_image_path_by_convention", convention)
            continue

        try:
            normalised = normalize_qwen_bbox_prediction(
                prediction,
                convention=convention,
                image_path=image_path,
                factor=_smart_resize_factor_of_record(record),
            )
        except Exception:  # noqa: BLE001 — eval must never crash on one record
            _bump("normalize_errors")
            _bump_convention("normalize_errors_by_convention", convention)
            continue

        md["prediction"] = json.dumps(normalised, ensure_ascii=False)
        rewritten += 1
        _bump("rewritten")
        _bump_convention("rewritten_by_convention", convention)
    return rewritten
