"""Person detection: a small `Detector` protocol and the RF-DETR implementation.

RF-DETR is an optional dependency (`[players]` extra) and is imported lazily, so the rest
of the package (and the tests, which use fake detectors) runs without it.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from footvision.video import iter_frames

FloatArray = NDArray[np.float64]
Image = NDArray[np.uint8]


@dataclass(frozen=True)
class FrameDetections:
    """People found in one frame: boxes (N, 4) x1 y1 x2 y2 in pixels, scores (N,)."""

    frame: int
    xyxy: FloatArray
    conf: FloatArray

    def __len__(self) -> int:
        return len(self.conf)


class Detector(Protocol):
    def __call__(self, images: Sequence[Image]) -> list[tuple[FloatArray, FloatArray]]:
        """Detect people in BGR images; one (xyxy, conf) pair per image."""
        ...


RFDETR_CLASSES = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "base": "RFDETRBase",
    "large": "RFDETRLarge",
}


def coco_class_id(name: str = "person") -> int:
    from rfdetr.assets.coco_classes import COCO_CLASSES

    return next(int(k) for k, v in COCO_CLASSES.items() if v == name)


class RFDETRDetector:
    """RF-DETR COCO checkpoint, one class (`person` by default), sha256-verified weights."""

    def __init__(
        self, size: str, weights: Path, device: str, threshold: float, class_name: str = "person"
    ) -> None:
        try:
            import rfdetr
        except ImportError as exc:  # pragma: no cover - depends on the installed extras
            raise RuntimeError("RF-DETR is not installed; run `uv sync --extra players`") from exc
        cls: Any = getattr(rfdetr, RFDETR_CLASSES[size])
        self.model = cls(pretrain_weights=str(weights), device=device)
        self.threshold = threshold
        self.class_id = coco_class_id(class_name)

    def __call__(self, images: Sequence[Image]) -> list[tuple[FloatArray, FloatArray]]:
        if not images:
            return []
        rgb = [np.ascontiguousarray(im[:, :, ::-1]) for im in images]
        preds = self.model.predict(rgb, threshold=self.threshold, include_source_image=False)
        if not isinstance(preds, list):
            preds = [preds]
        out: list[tuple[FloatArray, FloatArray]] = []
        for det in preds:
            keep = np.asarray(det.class_id) == self.class_id
            xyxy = np.asarray(det.xyxy, dtype=np.float64)[keep].reshape(-1, 4)
            conf = np.asarray(det.confidence, dtype=np.float64)[keep].reshape(-1)
            out.append((xyxy, conf))
        return out


def _batches(
    video: Path, every: int, batch: int, stop: int | None
) -> Iterator[tuple[list[int], list[Image]]]:
    idx: list[int] = []
    imgs: list[Image] = []
    for i, frame in enumerate(iter_frames(video, 0, stop)):
        if i % every:
            continue
        idx.append(i)
        imgs.append(frame)
        if len(idx) == batch:
            yield idx, imgs
            idx, imgs = [], []
    if idx:
        yield idx, imgs


def detect_video(
    video: Path, detector: Detector, every: int, batch: int, stop: int | None = None
) -> list[FrameDetections]:
    """Run `detector` on every `every`-th frame of `video`, `batch` frames at a time."""
    out: list[FrameDetections] = []
    for idx, imgs in _batches(video, every, batch, stop):
        for f, (xyxy, conf) in zip(idx, detector(imgs), strict=True):
            out.append(FrameDetections(f, xyxy, conf))
    return out
