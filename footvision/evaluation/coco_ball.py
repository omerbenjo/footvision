"""Per-frame ball detection measured on a third-party COCO export.

Uses the same per-frame counts as `evaluation.ball` (TP / FP1 / FP2 / FN / TN, 10 px at 1080p)
on one image per original (augmented copies are grouped by `training.coco_inspect`), plus a
looser "centre inside the labelled box" variant. Roboflow often stretches frames to a square;
images are un-stretched to `aspect` before detection and every coordinate is mapped to a
`REF_HEIGHT` frame of that aspect, so the tolerance means what it means for our videos.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from footvision.evaluation.ball import BASE_TOLERANCE_PX, REF_HEIGHT, BallCounts, metrics
from footvision.training.coco_inspect import CocoImage

Image = NDArray[np.uint8]
FloatArray = NDArray[np.float64]
Detect = Callable[[Sequence[Image]], list[tuple[FloatArray, FloatArray]]]
Box = tuple[float, float, float, float]

DEFAULT_THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


@dataclass(frozen=True)
class FrameResult:
    split: str
    stem: str
    gt: tuple[Box, ...]  # x, y, w, h in the reference frame
    pred: tuple[float, float, float] | None  # x, y, confidence of the best detection


def ball_boxes(im: CocoImage, ball_classes: Iterable[str] | None = None) -> tuple[Box, ...]:
    names = set(ball_classes) if ball_classes else None
    return tuple(
        b
        for b, c in zip(im.boxes, im.classes, strict=True)
        if (c in names if names is not None else "ball" in c.lower())
    )


def reference_size(aspect: float) -> tuple[float, float]:
    return REF_HEIGHT * aspect, float(REF_HEIGHT)


def run_detector(
    images: Sequence[CocoImage], detect: Detect, aspect: float = 16 / 9, batch: int = 8
) -> Iterator[tuple[CocoImage, FloatArray, FloatArray]]:
    """Detections per image as (xyxy, conf) in the reference frame, after un-stretching."""
    ref_w, ref_h = reference_size(aspect)
    for start in range(0, len(images), batch):
        chunk = images[start : start + batch]
        frames: list[Image] = []
        for im in chunk:
            bgr = cv2.imread(str(im.path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(im.path)
            h = bgr.shape[0]
            wide = cv2.resize(bgr, (round(h * aspect), h), interpolation=cv2.INTER_LINEAR)
            frames.append(np.asarray(wide, dtype=np.uint8))
        for im, frame, (xyxy, conf) in zip(chunk, frames, detect(frames), strict=True):
            scale = np.array([ref_w / frame.shape[1], ref_h / frame.shape[0]] * 2)
            yield im, np.asarray(xyxy, dtype=np.float64).reshape(-1, 4) * scale, conf


def to_reference(im: CocoImage, boxes: Iterable[Box], aspect: float) -> tuple[Box, ...]:
    ref_w, ref_h = reference_size(aspect)
    gx, gy = ref_w / im.width, ref_h / im.height
    return tuple((x * gx, y * gy, w * gx, h * gy) for x, y, w, h in boxes)


def detect_frames(
    images: Sequence[CocoImage],
    detect: Detect,
    aspect: float = 16 / 9,
    batch: int = 8,
    ball_classes: Iterable[str] | None = None,
) -> list[FrameResult]:
    out: list[FrameResult] = []
    for im, xyxy, conf in run_detector(images, detect, aspect, batch):
        pred = None
        if len(conf):
            k = int(np.argmax(conf))
            x1, y1, x2, y2 = (float(v) for v in xyxy[k])
            pred = ((x1 + x2) / 2, (y1 + y2) / 2, float(conf[k]))
        gt = to_reference(im, ball_boxes(im, ball_classes), aspect)
        out.append(FrameResult(im.split, im.stem, gt, pred))
    return out


def _hit(pred: tuple[float, float, float], gt: tuple[Box, ...], tol: float | None) -> bool:
    px, py, _ = pred
    for x, y, w, h in gt:
        if tol is None:
            if x <= px <= x + w and y <= py <= y + h:
                return True
        elif np.hypot(px - (x + w / 2), py - (y + h / 2)) <= tol:
            return True
    return False


def count(results: Iterable[FrameResult], threshold: float, tol: float | None) -> BallCounts:
    """Per-frame counts; `tol=None` means "predicted centre inside a labelled box"."""
    tp = fp1 = fp2 = fn = tn = 0
    for r in results:
        pv = r.pred is not None and r.pred[2] >= threshold
        if r.gt and pv:
            assert r.pred is not None
            if _hit(r.pred, r.gt, tol):
                tp += 1
            else:
                fp1 += 1
        elif r.gt:
            fn += 1
        elif pv:
            fp2 += 1
        else:
            tn += 1
    return BallCounts(tp=tp, fp1=fp1, fp2=fp2, fn=fn, tn=tn)


def summarise(
    results: Sequence[FrameResult],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    tolerance_px: float = BASE_TOLERANCE_PX,
) -> dict[str, object]:
    def table(rs: list[FrameResult]) -> dict[str, object]:
        rows = {
            f"{t:g}": {
                "spec_10px": metrics(count(rs, t, tolerance_px)).to_json(),
                "centre_in_box": metrics(count(rs, t, None)).to_json(),
            }
            for t in thresholds
        }
        best = max(thresholds, key=lambda t: metrics(count(rs, t, tolerance_px)).f1)
        return {
            "frames": len(rs),
            "with_ball": sum(bool(r.gt) for r in rs),
            "best_threshold": best,
            "by_threshold": rows,
        }

    splits = sorted({r.split for r in results})
    out: dict[str, object] = {"all": table(list(results))}
    for s in splits:
        out[s] = table([r for r in results if r.split == s])
    return out
