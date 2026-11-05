"""Unit tests for the legacy visual backend helpers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from surgagent.toolbox.visual_backend import GroundingDinoSamBackend, VisualBackendConfig


class _DummyNoGrad:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


class _DummyTorch:
    def no_grad(self):
        return _DummyNoGrad()


class _DummyImage:
    size = (640, 480)


class _DetectProcessorWithFallback:
    def __init__(self) -> None:
        self.calls: list[tuple[float, float]] = []
        self.last_text = ""

    def __call__(self, *, images, text, return_tensors):  # noqa: ANN001
        self.last_text = text
        return {"input_ids": [1, 2, 3]}

    def post_process_grounded_object_detection(
        self,
        *,
        outputs,  # noqa: ANN001
        input_ids,  # noqa: ANN001
        target_sizes,  # noqa: ANN001
        box_threshold: float,
        text_threshold: float,
    ):
        self.calls.append((box_threshold, text_threshold))
        if len(self.calls) == 1:
            return [{"boxes": [], "scores": [], "labels": []}]
        return [{"boxes": [[10.0, 20.0, 30.0, 40.0]], "scores": [0.12], "labels": []}]


class _DetectProcessorSinglePass:
    def __init__(self) -> None:
        self.calls: list[tuple[float, float]] = []
        self.last_text = ""

    def __call__(self, *, images, text, return_tensors):  # noqa: ANN001
        self.last_text = text
        return {"input_ids": [4, 5, 6]}

    def post_process_grounded_object_detection(
        self,
        *,
        outputs,  # noqa: ANN001
        input_ids,  # noqa: ANN001
        target_sizes,  # noqa: ANN001
        box_threshold: float,
        text_threshold: float,
    ):
        self.calls.append((box_threshold, text_threshold))
        return [{"boxes": [[1.0, 2.0, 3.0, 4.0]], "scores": [0.9], "labels": ["grasper"]}]


def _build_backend(processor):
    backend = GroundingDinoSamBackend(
        config=VisualBackendConfig(
            grounding_box_threshold=0.35,
            grounding_text_threshold=0.25,
        )
    )
    backend._load_image = lambda _path: _DummyImage()  # noqa: SLF001
    backend._ensure_detector_loaded = lambda: _DummyTorch()  # noqa: SLF001
    backend._to_device_dict = lambda x: x  # noqa: SLF001
    backend._det_processor = processor  # noqa: SLF001
    backend._det_model = lambda **kwargs: object()  # noqa: SLF001, ARG005
    return backend


def test_detect_retries_post_process_with_relaxed_thresholds():
    processor = _DetectProcessorWithFallback()
    backend = _build_backend(processor)

    detections = backend.detect(image_path="unused.png", prompt="grasper", top_k=10)

    assert len(detections) == 1
    assert detections[0]["label"] == "grasper"
    assert detections[0]["score"] == 0.12
    assert processor.calls == [(0.35, 0.25), (0.0, 0.0)]
    assert processor.last_text.endswith(".")


def test_detect_uses_single_pass_when_initial_post_process_has_boxes():
    processor = _DetectProcessorSinglePass()
    backend = _build_backend(processor)

    detections = backend.detect(image_path="unused.png", prompt="grasper", top_k=10)

    assert len(detections) == 1
    assert detections[0]["label"] == "grasper"
    assert processor.calls == [(0.35, 0.25)]
