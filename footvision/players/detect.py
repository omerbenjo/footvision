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


def model_class_id(class_names: Sequence[str], name: str) -> int:
    """The `class_id` RF-DETR predicts for `name`.

    COCO checkpoints predict COCO category ids (person = 1); a fine-tuned checkpoint
    predicts the 0-based index into its own `class_names`.
    """
    if len(class_names) >= 80:
        return coco_class_id(name)
    names = list(class_names)
    if name not in names:
        raise ValueError(f"class {name!r} not in checkpoint classes {names}")
    return names.index(name)


class RFDETRDetector:
    """RF-DETR checkpoint, one class kept (`person` by default).

    `weights` is the sha256-verified COCO checkpoint or a fine-tuned one
    (`footvision train detector`), loaded with weights-only unpickling.
    """

    def __init__(
        self,
        size: str,
        weights: Path,
        device: str,
        threshold: float,
        class_name: str = "person",
        fine_tuned: bool = False,
    ) -> None:
        try:
            import rfdetr
        except ImportError as exc:  # pragma: no cover - depends on the installed extras
            raise RuntimeError("RF-DETR is not installed; run `uv sync --extra players`") from exc
        self.model: Any
        if fine_tuned:
            # Restores the trained model's own config (class names, input resolution);
            # `pretrain_weights` would rebuild it at the size's default resolution.
            base: Any = getattr(rfdetr, "RFDETR")  # noqa: B009 - not in rfdetr's __all__
            self.model = base.from_checkpoint(str(weights), device=device)
        else:
            cls: Any = getattr(rfdetr, RFDETR_CLASSES[size])
            self.model = cls(pretrain_weights=str(weights), device=device)
        self.threshold = threshold
        self.class_id = model_class_id(self.model.class_names, class_name)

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
