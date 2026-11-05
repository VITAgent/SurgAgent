"""Proposal-first SAM2 backend with lazy automatic mask generation.

Replaces the earlier SAM v1 + SurgiSAM2 dual-backend setup. Only SAM2 via
HuggingFace's ``transformers.pipeline("mask-generation", ...)`` survives —
the class-agnostic SAM v1 ViT checkpoints and Meta's native ``sam2``
package code path (for SurgiSAM2's .pt fine-tuned weights) were both
retired after empirical results showed SurgiSAM2's semantic fine-tune
produces proposals that don't align with cholect50's "working end only"
GT, and SAM v1 is strictly worse than SAM2 on the same pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from surgagent.toolbox.perception_backend import (
    PerceptionBackend,
    ProposalBBox,
    ProposalCenter,
    RawPerception,
    RawProposal,
)


@dataclass
class Sam2ProposalBackendConfig:
    model_id: str = "facebook/sam2-hiera-base-plus"
    device: str | int | None = None
    # Fail loudly if CUDA isn't available instead of silently falling back
    # to CPU. Silent CPU SAM2 is ~100x slower and has stranded sweep jobs
    # in the past — enable unless you really want a CPU debug run.
    require_cuda: bool = True
    # Mask-generator thresholds, forwarded at **call time** to the HF
    # pipeline's ``generator(image, **kw)`` call (Meta / HF defaults are
    # ``pred_iou=0.8`` / ``stability=0.95``, calibrated for natural images
    # and empirically too strict for laparoscopic frames — we relax both).
    points_per_batch: int | None = None
    points_per_side: int | None = None
    pred_iou_thresh: float | None = 0.7
    stability_score_thresh: float | None = 0.9


class Sam2ProposalBackend(PerceptionBackend):
    """Lazy loader/executor for SAM2 automatic mask generation."""

    def __init__(self, config: Sam2ProposalBackendConfig | None = None) -> None:
        self.config = config or Sam2ProposalBackendConfig()
        self._image_cls: Any = None
        self._mask_generator: Any = None

    def infer(self, image_path: str | Path) -> RawPerception:
        image = self._load_image(image_path)
        width, height = image.size
        call_kwargs: dict[str, Any] = {}
        if self.config.points_per_batch is not None:
            call_kwargs["points_per_batch"] = self.config.points_per_batch
        if self.config.points_per_side is not None:
            call_kwargs["points_per_side"] = self.config.points_per_side
        if self.config.pred_iou_thresh is not None:
            call_kwargs["pred_iou_thresh"] = self.config.pred_iou_thresh
        if self.config.stability_score_thresh is not None:
            call_kwargs["stability_score_thresh"] = self.config.stability_score_thresh
        outputs = self._ensure_mask_generator()(image, **call_kwargs)
        proposals = self._normalize_outputs(
            outputs=outputs, width=width, height=height, image=image
        )
        return RawPerception(
            proposals=proposals,
            image_width=width,
            image_height=height,
            backend_metadata={
                "backend": "sam2_proposal",
                "model_id": self.config.model_id,
                "raw_proposal_count": len(proposals),
            },
        )

    def _ensure_mask_generator(self) -> Any:
        if self._mask_generator is not None:
            return self._mask_generator
        try:
            from transformers import pipeline  # type: ignore[import-not-found]
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "SAM2 proposal backend requires transformers with SAM2 "
                "support (transformers >= 4.55 recommended)."
            ) from exc

        kwargs: dict[str, Any] = {
            "task": "mask-generation",
            "model": self.config.model_id,
        }
        if self.config.device is not None:
            kwargs["device"] = self.config.device
        elif self.config.require_cuda:
            try:
                import torch  # type: ignore[import-not-found]  # noqa: PLC0415
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "SAM2 proposal backend requires torch. Install torch with CUDA."
                ) from exc
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "SAM2 proposal backend requires CUDA (require_cuda=True). "
                    "torch.cuda.is_available() returned False — SAM2 on CPU is "
                    "too slow to be useful."
                )
            kwargs["device"] = "cuda:0"
        self._mask_generator = pipeline(**kwargs)
        return self._mask_generator

    def _load_image(self, image_path: str | Path) -> Any:
        path = Path(image_path)
        if not path.exists():
            raise RuntimeError(f"Image path not found: {path}")
        if self._image_cls is None:
            try:
                from PIL import Image  # type: ignore[import-not-found]
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "SAM proposal backend requires pillow for image loading."
                ) from exc
            self._image_cls = Image
        return self._image_cls.open(path).convert("RGB")

    def _normalize_outputs(
        self,
        *,
        outputs: Any,
        width: int,
        height: int,
        image: Any = None,
    ) -> list[RawProposal]:
        # Luminance plane, used to flag regions that are essentially black.
        # SAM scores mask *quality*, so the endoscope's letterbox border — a
        # large, perfectly crisp, unambiguous shape — routinely comes back at
        # ~0.99 while containing nothing at all.
        luminance = self._luminance_plane(image)
        proposals: list[RawProposal] = []
        for idx, record in enumerate(self._extract_records(outputs)):
            if not isinstance(record, dict):
                continue
            mask = self._extract_mask_array(record)
            bbox = self._extract_bbox(record, mask=mask)
            if bbox is None:
                continue
            score = self._extract_score(record)
            mask_area = self._mask_area(mask) if mask is not None else int(round(bbox.w * bbox.h))
            area_ratio = 0.0
            if width > 0 and height > 0:
                area_ratio = float(mask_area) / float(width * height)
            center = ProposalCenter(
                x=float(bbox.x1 + (bbox.w / 2.0)),
                y=float(bbox.y1 + (bbox.h / 2.0)),
            )
            proposals.append(
                RawProposal(
                    # 1-indexed id in this backend's raw emission order. It is
                    # NOT the number the VLM sees: the sort below, and the sort
                    # + top-K in ``filter_proposals``, both reorder the list
                    # without renumbering. ``_run_perceive`` reassigns
                    # ``proposal_id`` to the final list position right before
                    # the JSON and the overlay are built, so that the id and
                    # the mark stamped on the image agree.
                    proposal_id=str(idx + 1),
                    score=score,
                    bbox=bbox,
                    mask_area=mask_area,
                    area_ratio=area_ratio,
                    center=center,
                    mask=mask,
                    dark_pixel_fraction=self._dark_pixel_fraction(
                        luminance=luminance, mask=mask, bbox=bbox
                    ),
                    metadata={
                        "stability_score": self._maybe_float(record.get("stability_score")),
                        "predicted_iou": self._maybe_float(record.get("predicted_iou")),
                    },
                )
            )
        proposals.sort(key=lambda item: (item.score, item.area_ratio), reverse=True)
        return proposals

    def _extract_records(self, outputs: Any) -> list[Any]:
        if isinstance(outputs, list):
            return outputs
        if isinstance(outputs, dict):
            for key in ("annotations", "predictions", "results"):
                value = outputs.get(key)
                if isinstance(value, list):
                    return value
            masks = self._as_sequence(outputs.get("masks"))
            if masks is not None:
                scores = self._as_sequence(outputs.get("scores"))
                bbox_value = outputs.get("bboxes")
                if bbox_value is None:
                    bbox_value = outputs.get("boxes")
                bboxes = self._as_sequence(bbox_value)
                records: list[dict[str, Any]] = []
                for idx, mask in enumerate(masks):
                    record: dict[str, Any] = {"mask": mask}
                    if scores is not None and idx < len(scores):
                        record["score"] = scores[idx]
                    if bboxes is not None and idx < len(bboxes):
                        record["bbox"] = bboxes[idx]
                    records.append(record)
                return records
        return []

    def _extract_mask_array(self, record: dict[str, Any]) -> np.ndarray | None:
        for key in ("mask", "segmentation", "bitmap"):
            if key not in record:
                continue
            return self._to_bool_array(record[key])
        return None

    def _extract_bbox(
        self,
        record: dict[str, Any],
        *,
        mask: np.ndarray | None,
    ) -> ProposalBBox | None:
        bbox_value = record.get("bbox")
        if bbox_value is None:
            bbox_value = record.get("box")
        if bbox_value is not None:
            bbox = self._coerce_bbox(bbox_value)
            if bbox is not None:
                return bbox
        if mask is None:
            return None
        return self._bbox_from_mask(mask)

    # A pixel at or below this 8-bit luminance counts as black. Endoscope
    # letterbox pixels sit at 0-2; the darkest real tissue observed in the
    # C1/C3 frames stays well above this.
    DARK_PIXEL_LUMINANCE = 10.0

    @staticmethod
    def _luminance_plane(image: Any) -> Any:
        """Greyscale array for *image*, or ``None`` if it cannot be derived."""
        if image is None:
            return None
        try:
            import numpy as np  # noqa: PLC0415

            if hasattr(image, "convert"):  # PIL.Image
                return np.asarray(image.convert("L"), dtype=float)
            arr = np.asarray(image, dtype=float)
            if arr.ndim == 2:
                return arr
            if arr.ndim == 3 and arr.shape[2] >= 3:
                # Rec. 601 luma, matching PIL's "L" conversion.
                return (
                    0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
                )
        except Exception:  # noqa: BLE001 - never fail perception over a stat
            return None
        return None

    @classmethod
    def _dark_pixel_fraction(
        cls, *, luminance: Any, mask: Any, bbox: ProposalBBox
    ) -> float | None:
        """Share of the region's pixels that are essentially black.

        Measured over the mask when one is available (the region actually
        segmented), else over the bbox. Returns ``None`` when no luminance
        plane could be derived, so callers can tell "not dark" apart from
        "not measured".
        """
        if luminance is None:
            return None
        try:
            import numpy as np  # noqa: PLC0415

            if mask is not None:
                mask_arr = np.asarray(mask, dtype=bool)
                if mask_arr.shape == luminance.shape and mask_arr.any():
                    return float(
                        (luminance[mask_arr] <= cls.DARK_PIXEL_LUMINANCE).mean()
                    )
            height, width = luminance.shape
            x1 = max(0, int(bbox.x1))
            y1 = max(0, int(bbox.y1))
            x2 = min(width, int(bbox.x1 + bbox.w))
            y2 = min(height, int(bbox.y1 + bbox.h))
            if x2 <= x1 or y2 <= y1:
                return None
            patch = luminance[y1:y2, x1:x2]
            return float((patch <= cls.DARK_PIXEL_LUMINANCE).mean())
        except Exception:  # noqa: BLE001 - never fail perception over a stat
            return None

    @staticmethod
    def _extract_score(record: dict[str, Any]) -> float:
        for key in ("score", "predicted_iou", "stability_score"):
            value = Sam2ProposalBackend._maybe_float(record.get(key))
            if value is not None:
                return value
        return 0.0

    def _as_sequence(self, value: Any) -> list[Any] | None:
        if value is None:
            return None
        if isinstance(value, list):
            return value
        if isinstance(value, tuple):
            return list(value)
        if hasattr(value, "detach"):
            value = value.detach().cpu()
        if isinstance(value, np.ndarray):
            if value.ndim == 0:
                return [value.item()]
            return list(value)
        if hasattr(value, "tolist") and not isinstance(value, (str, bytes, dict)):
            converted = value.tolist()
            if isinstance(converted, list):
                return converted
            return [converted]
        if isinstance(value, (str, bytes, dict)):
            return None
        try:
            return list(value)
        except TypeError:
            return None

    @staticmethod
    def _mask_area(mask: np.ndarray | None) -> int:
        if mask is None:
            return 0
        return int(np.count_nonzero(mask))

    def _to_bool_array(self, value: Any) -> np.ndarray | None:
        if value is None:
            return None
        array = value
        if hasattr(array, "detach"):
            array = array.detach().cpu().numpy()
        elif hasattr(array, "numpy") and not isinstance(array, np.ndarray):
            array = array.numpy()
        elif hasattr(array, "__array__") and not isinstance(array, np.ndarray):
            array = np.asarray(array)
        elif hasattr(array, "convert"):
            array = np.asarray(array)
        elif isinstance(array, list):
            array = np.asarray(array)
        if not isinstance(array, np.ndarray):
            return None
        squeezed = np.squeeze(array)
        if squeezed.ndim != 2:
            return None
        return squeezed.astype(bool)

    def _coerce_bbox(self, value: Any) -> ProposalBBox | None:
        if isinstance(value, dict):
            if {"x1", "y1", "w", "h"}.issubset(value):
                try:
                    return ProposalBBox(
                        x1=float(value["x1"]),
                        y1=float(value["y1"]),
                        w=max(0.0, float(value["w"])),
                        h=max(0.0, float(value["h"])),
                    )
                except (TypeError, ValueError):
                    return None
            if {"x1", "y1", "x2", "y2"}.issubset(value):
                try:
                    x1 = float(value["x1"])
                    y1 = float(value["y1"])
                    x2 = float(value["x2"])
                    y2 = float(value["y2"])
                except (TypeError, ValueError):
                    return None
                return ProposalBBox(
                    x1=x1,
                    y1=y1,
                    w=max(0.0, x2 - x1),
                    h=max(0.0, y2 - y1),
                )
            if {"xmin", "ymin", "xmax", "ymax"}.issubset(value):
                try:
                    x1 = float(value["xmin"])
                    y1 = float(value["ymin"])
                    x2 = float(value["xmax"])
                    y2 = float(value["ymax"])
                except (TypeError, ValueError):
                    return None
                return ProposalBBox(
                    x1=x1,
                    y1=y1,
                    w=max(0.0, x2 - x1),
                    h=max(0.0, y2 - y1),
                )
        if isinstance(value, (list, tuple)) and len(value) == 4:
            try:
                x1, y1, x2, y2 = [float(v) for v in value]
            except (TypeError, ValueError):
                return None
            return ProposalBBox(
                x1=x1,
                y1=y1,
                w=max(0.0, x2 - x1),
                h=max(0.0, y2 - y1),
            )
        return None

    @staticmethod
    def _bbox_from_mask(mask: np.ndarray) -> ProposalBBox | None:
        ys, xs = np.where(mask)
        if xs.size == 0 or ys.size == 0:
            return None
        x1 = float(xs.min())
        y1 = float(ys.min())
        x2 = float(xs.max() + 1)
        y2 = float(ys.max() + 1)
        return ProposalBBox(
            x1=x1,
            y1=y1,
            w=max(0.0, x2 - x1),
            h=max(0.0, y2 - y1),
        )

    @staticmethod
    def _maybe_float(value: Any) -> float | None:
        if value is None:
            return None
        if hasattr(value, "detach"):
            value = value.detach().cpu()
        if isinstance(value, np.ndarray):
            if value.size != 1:
                return None
            value = value.item()
        elif hasattr(value, "item") and not isinstance(value, (int, float)):
            try:
                value = value.item()
            except (TypeError, ValueError):
                return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
