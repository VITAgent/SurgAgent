"""Legacy local visual backend for detect/segment helpers.

This module is kept for compatibility and experiments that still depend on the
older GroundingDINO + SAM path. The main SurgAgentGym environment no longer
uses it by default; proposal-first perception now goes through ``perceive()``
and ``Sam2ProposalBackend``.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any


@dataclass
class VisualBackendConfig:
    detector_model_id: str = "IDEA-Research/grounding-dino-base"
    segmenter_model_id: str = "facebook/sam-vit-base"
    device: str | None = None
    grounding_box_threshold: float = 0.35
    grounding_text_threshold: float = 0.25


class GroundingDinoSamBackend:
    """Lazy loader/executor for GroundingDINO + SAM inference."""

    def __init__(self, config: VisualBackendConfig | None = None) -> None:
        self.config = config or VisualBackendConfig()
        self._torch: Any = None
        self._pil_image: Any = None

        self._det_processor: Any = None
        self._det_model: Any = None

        self._seg_processor: Any = None
        self._seg_model: Any = None

        self._device: Any = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(
        self,
        image_path: str | Path,
        prompt: str,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Run GroundingDINO detection and return normalized detection records."""
        image = self._load_image(image_path)
        torch = self._ensure_detector_loaded()
        prompt = self._normalize_grounding_prompt(prompt)

        inputs = self._det_processor(images=image, text=prompt, return_tensors="pt")
        inputs = self._to_device_dict(inputs)

        with torch.no_grad():
            outputs = self._det_model(**inputs)

        post_process = getattr(
            self._det_processor, "post_process_grounded_object_detection", None
        )
        if not callable(post_process):
            raise RuntimeError(
                "Loaded GroundingDINO processor does not expose "
                "post_process_grounded_object_detection()."
            )

        input_ids = inputs.get("input_ids")
        processed = self._post_process_grounding_outputs(
            post_process=post_process,
            outputs=outputs,
            input_ids=input_ids,
            target_size=image.size[::-1],  # (height, width)
            box_threshold=float(self.config.grounding_box_threshold),
            text_threshold=float(self.config.grounding_text_threshold),
        )
        if not processed:
            return []

        result = processed[0]
        boxes = result.get("boxes", [])
        scores = result.get("scores", [])
        labels = result.get("labels", [])
        box_items = boxes.tolist() if hasattr(boxes, "tolist") else list(boxes)
        score_items = scores.tolist() if hasattr(scores, "tolist") else list(scores)
        label_items = labels.tolist() if hasattr(labels, "tolist") else list(labels)

        detections: list[dict[str, Any]] = []
        for idx, box in enumerate(box_items):
            box_vals = box.tolist() if hasattr(box, "tolist") else box
            if box_vals is None or len(box_vals) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in box_vals]
            score_val = float(score_items[idx]) if idx < len(score_items) else 0.0
            label_val = (
                label_items[idx]
                if idx < len(label_items)
                else prompt.rstrip(".")
            )
            detections.append(
                {
                    "label": str(label_val),
                    "score": score_val,
                    "bbox": {
                        "x1": x1,
                        "y1": y1,
                        "w": max(0.0, x2 - x1),
                        "h": max(0.0, y2 - y1),
                    },
                }
            )

        detections.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
        if top_k > 0:
            return detections[:top_k]
        return detections

    def segment(
        self,
        image_path: str | Path,
        boxes: list[dict[str, Any]] | None = None,
        seed_point: list[float] | None = None,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Run SAM segmentation from boxes or seed point.

        Returns compact segment descriptors (bbox + area + score), not full masks.
        """
        image = self._load_image(image_path)
        torch = self._ensure_segmenter_loaded()

        width, height = image.size
        input_boxes = self._prepare_boxes(boxes or [], width=width, height=height)
        input_points, input_labels = self._prepare_point(seed_point, width=width, height=height)

        kwargs: dict[str, Any] = {"images": image, "return_tensors": "pt"}
        if input_boxes:
            kwargs["input_boxes"] = [input_boxes]
        elif input_points is not None and input_labels is not None:
            kwargs["input_points"] = [input_points]
            kwargs["input_labels"] = [input_labels]
        else:
            kwargs["input_points"] = [[[width / 2.0, height / 2.0]]]
            kwargs["input_labels"] = [[1]]

        inputs = self._seg_processor(**kwargs)
        inputs = self._to_device_dict(inputs)

        with torch.no_grad():
            outputs = self._seg_model(**inputs)

        pred_masks = outputs.pred_masks.detach().cpu()
        iou_scores = outputs.iou_scores.detach().cpu()
        post_process_masks = self._seg_processor.image_processor.post_process_masks
        original_sizes = inputs["original_sizes"].detach().cpu()
        reshaped_sizes = inputs["reshaped_input_sizes"].detach().cpu()
        pp_params = inspect.signature(post_process_masks).parameters
        if "pred_masks" in pp_params:
            post_masks = post_process_masks(
                pred_masks=pred_masks,
                original_sizes=original_sizes,
                reshaped_input_sizes=reshaped_sizes,
            )
        else:
            post_masks = post_process_masks(pred_masks, original_sizes, reshaped_sizes)
        if not post_masks:
            return []

        mask_batch = post_masks[0]
        segments = self._masks_to_segments(mask_batch=mask_batch, iou_scores=iou_scores)
        segments.sort(key=lambda s: float(s.get("score", 0.0)), reverse=True)
        if top_k > 0:
            return segments[:top_k]
        return segments

    # ------------------------------------------------------------------
    # Loading / imports
    # ------------------------------------------------------------------

    def _ensure_detector_loaded(self) -> Any:
        torch, image_cls, AutoModelForZeroShotObjectDetection, AutoProcessor = (
            self._import_detector_stack()
        )
        self._torch = torch
        self._pil_image = image_cls
        self._ensure_device()

        if self._det_processor is None:
            self._det_processor = AutoProcessor.from_pretrained(self.config.detector_model_id)
        if self._det_model is None:
            self._det_model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.config.detector_model_id
            )
            self._det_model.to(self._device)
            self._det_model.eval()
        return torch

    def _ensure_segmenter_loaded(self) -> Any:
        torch, image_cls, SamModel, SamProcessor = self._import_segmenter_stack()
        self._torch = torch
        self._pil_image = image_cls
        self._ensure_device()

        if self._seg_processor is None:
            self._seg_processor = SamProcessor.from_pretrained(self.config.segmenter_model_id)
        if self._seg_model is None:
            self._seg_model = SamModel.from_pretrained(self.config.segmenter_model_id)
            self._seg_model.to(self._device)
            self._seg_model.eval()
        return torch

    def _ensure_device(self) -> None:
        if self._device is not None:
            return
        torch = self._torch
        if self.config.device:
            self._device = torch.device(self.config.device)
        else:
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _import_detector_stack() -> tuple[Any, Any, Any, Any]:
        try:
            import torch  # type: ignore[import-not-found]
            from PIL import Image  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForZeroShotObjectDetection,
                AutoProcessor,
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "GroundingDINO backend requires torch, pillow, and transformers. "
                "Install dependencies for local visual inference."
            ) from exc
        return torch, Image, AutoModelForZeroShotObjectDetection, AutoProcessor

    @staticmethod
    def _import_segmenter_stack() -> tuple[Any, Any, Any, Any]:
        try:
            import torch  # type: ignore[import-not-found]
            from PIL import Image  # type: ignore[import-not-found]
            from transformers import SamModel, SamProcessor  # type: ignore[import-not-found]
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "SAM backend requires torch, pillow, and transformers. "
                "Install dependencies for local visual inference."
            ) from exc
        return torch, Image, SamModel, SamProcessor

    # ------------------------------------------------------------------
    # Data conversion helpers
    # ------------------------------------------------------------------

    def _load_image(self, image_path: str | Path) -> Any:
        path = Path(image_path)
        if not path.exists():
            raise RuntimeError(f"Image path not found: {path}")
        if self._pil_image is None:
            _, image_cls, _, _ = self._import_detector_stack()
            self._pil_image = image_cls
        return self._pil_image.open(path).convert("RGB")

    def _to_device_dict(self, inputs: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in inputs.items():
            out[key] = value.to(self._device) if hasattr(value, "to") else value
        return out

    @staticmethod
    def _normalize_grounding_prompt(prompt: str) -> str:
        cleaned = str(prompt or "").strip()
        if not cleaned:
            cleaned = "surgical instrument"
        if not cleaned.endswith("."):
            cleaned = f"{cleaned}."
        return cleaned

    def _post_process_grounding_outputs(
        self,
        *,
        post_process: Any,
        outputs: Any,
        input_ids: Any,
        target_size: tuple[int, int],
        box_threshold: float,
        text_threshold: float,
    ) -> list[dict[str, Any]]:
        params = inspect.signature(post_process).parameters

        def _run(th_box: float, th_text: float) -> list[dict[str, Any]]:
            pp_kwargs: dict[str, Any] = {
                "outputs": outputs,
                "target_sizes": [target_size],
            }
            if "input_ids" in params:
                if input_ids is None:
                    raise RuntimeError(
                        "GroundingDINO processor output is missing input_ids required for post-process."
                    )
                pp_kwargs["input_ids"] = input_ids
            if "box_threshold" in params:
                pp_kwargs["box_threshold"] = float(th_box)
            elif "threshold" in params:
                pp_kwargs["threshold"] = float(th_box)
            if "text_threshold" in params:
                pp_kwargs["text_threshold"] = float(th_text)
            return post_process(**pp_kwargs)

        processed = _run(box_threshold, text_threshold)
        if self._has_processed_detections(processed):
            return processed
        return _run(0.0, 0.0)

    @staticmethod
    def _has_processed_detections(processed: Any) -> bool:
        if not isinstance(processed, list) or not processed:
            return False
        result = processed[0]
        if not isinstance(result, dict):
            return False
        boxes = result.get("boxes")
        if boxes is None:
            return False
        if hasattr(boxes, "numel"):
            try:
                return int(boxes.numel()) > 0
            except Exception:  # noqa: BLE001
                return False
        try:
            return len(boxes) > 0
        except TypeError:
            return False

    @staticmethod
    def _prepare_boxes(
        boxes: list[dict[str, Any]],
        *,
        width: int,
        height: int,
    ) -> list[list[float]]:
        prepared: list[list[float]] = []
        for det in boxes:
            bbox = det.get("bbox") if isinstance(det, dict) else None
            if not isinstance(bbox, dict):
                continue
            if not all(k in bbox for k in ("x1", "y1", "w", "h")):
                continue
            try:
                x1 = float(bbox["x1"])
                y1 = float(bbox["y1"])
                w = float(bbox["w"])
                h = float(bbox["h"])
            except (TypeError, ValueError):
                continue
            if max(abs(x1), abs(y1), abs(w), abs(h)) <= 1.5:
                x1 *= width
                y1 *= height
                w *= width
                h *= height
            x2 = x1 + w
            y2 = y1 + h
            prepared.append(
                [
                    max(0.0, min(float(width), x1)),
                    max(0.0, min(float(height), y1)),
                    max(0.0, min(float(width), x2)),
                    max(0.0, min(float(height), y2)),
                ]
            )
        return prepared

    @staticmethod
    def _prepare_point(
        seed_point: list[float] | None,
        *,
        width: int,
        height: int,
    ) -> tuple[list[list[float]] | None, list[int] | None]:
        if not isinstance(seed_point, list) or len(seed_point) < 2:
            return None, None
        if not all(isinstance(v, (int, float)) for v in seed_point[:2]):
            return None, None
        x = float(seed_point[0])
        y = float(seed_point[1])
        if max(abs(x), abs(y)) <= 1.5:
            x *= width
            y *= height
        x = max(0.0, min(float(width), x))
        y = max(0.0, min(float(height), y))
        return [[x, y]], [1]

    def _masks_to_segments(self, mask_batch: Any, iou_scores: Any) -> list[dict[str, Any]]:
        """Convert SAM post-processed masks to compact segment descriptors."""
        torch = self._torch
        segments: list[dict[str, Any]] = []

        if mask_batch.ndim == 4:
            prompt_count = mask_batch.shape[0]
            for prompt_idx in range(prompt_count):
                prompt_masks = mask_batch[prompt_idx]
                prompt_scores = (
                    iou_scores[0][prompt_idx]
                    if iou_scores.ndim >= 3
                    else iou_scores[0]
                )
                best_idx = int(torch.argmax(prompt_scores).item()) if prompt_scores.numel() else 0
                score = float(prompt_scores[best_idx].item()) if prompt_scores.numel() else 0.0
                mask = prompt_masks[best_idx] > 0
                seg = self._mask_to_segment(mask=mask, score=score)
                if seg is not None:
                    segments.append(seg)
            return segments

        if mask_batch.ndim == 3:
            num_masks = mask_batch.shape[0]
            scores = iou_scores[0] if iou_scores.ndim >= 2 else iou_scores
            for idx in range(num_masks):
                score = float(scores[idx].item()) if idx < len(scores) else 0.0
                mask = mask_batch[idx] > 0
                seg = self._mask_to_segment(mask=mask, score=score)
                if seg is not None:
                    segments.append(seg)
            return segments

        return segments

    @staticmethod
    def _mask_to_segment(mask: Any, score: float) -> dict[str, Any] | None:
        ys, xs = mask.nonzero(as_tuple=True)
        if len(xs) == 0 or len(ys) == 0:
            return None
        x1 = int(xs.min().item())
        x2 = int(xs.max().item())
        y1 = int(ys.min().item())
        y2 = int(ys.max().item())
        area = int(mask.sum().item())
        return {
            "score": float(score),
            "bbox": {
                "x1": float(x1),
                "y1": float(y1),
                "w": float(max(0, x2 - x1)),
                "h": float(max(0, y2 - y1)),
            },
            "mask_area": area,
            "mask_hint": "sam",
        }
