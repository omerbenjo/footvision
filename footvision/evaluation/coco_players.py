"""Person-detector recall on a third-party COCO export with player boxes.

Only players are labelled in such exports (referees, ball crew and spectators are not), so
precision is not measurable: the report gives recall per labelled class at IoU >= `iou_min`
(one-to-one Hungarian matching) and the mean number of unmatched detections per frame, which
the pipeline's court filter has to remove.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from footvision.evaluation.coco_ball import Box, Detect, run_detector, to_reference
from footvision.training.coco_inspect import CocoImage

FloatArray = NDArray[np.float64]
DEFAULT_THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6)


@dataclass(frozen=True)
class PlayerFrame:
    split: str
    stem: str
    gt: tuple[Box, ...]  # x, y, w, h in the reference frame
    gt_classes: tuple[str, ...]
    xyxy: FloatArray  # detections in the reference frame
    conf: FloatArray


def detect_players(
    images: Sequence[CocoImage], detect: Detect, aspect: float = 16 / 9, batch: int = 8
) -> list[PlayerFrame]:
    return [
        PlayerFrame(im.split, im.stem, to_reference(im, im.boxes, aspect), im.classes, xyxy, conf)
        for im, xyxy, conf in run_detector(images, detect, aspect, batch)
    ]


def iou_matrix(gt: Sequence[Box], xyxy: FloatArray) -> FloatArray:
    if not gt or not len(xyxy):
        return np.zeros((len(gt), len(xyxy)))
    g = np.array([(x, y, x + w, y + h) for x, y, w, h in gt], dtype=np.float64)
    x1 = np.maximum(g[:, None, 0], xyxy[None, :, 0])
    y1 = np.maximum(g[:, None, 1], xyxy[None, :, 1])
    x2 = np.minimum(g[:, None, 2], xyxy[None, :, 2])
    y2 = np.minimum(g[:, None, 3], xyxy[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_g = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    area_p = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    return np.asarray(inter / (area_g[:, None] + area_p[None, :] - inter + 1e-9), dtype=np.float64)


def matched(gt: Sequence[Box], xyxy: FloatArray, iou_min: float) -> list[bool]:
    """Per GT box: matched one-to-one to a detection with IoU >= iou_min."""
    iou = iou_matrix(gt, xyxy)
    hit = [False] * len(gt)
    if iou.size:
        rows, cols = linear_sum_assignment(-iou)
        for r, c in zip(rows, cols, strict=True):
            hit[int(r)] = bool(iou[r, c] >= iou_min)
    return hit


def recall(
    frames: Sequence[PlayerFrame], threshold: float, iou_min: float = 0.5
) -> dict[str, object]:
    total: Counter[str] = Counter()
    found: Counter[str] = Counter()
    extra = 0
    all_found = 0
    for f in frames:
        keep = f.xyxy[f.conf >= threshold]
        hits = matched(f.gt, keep, iou_min)
        for cls, hit in zip(f.gt_classes, hits, strict=True):
            total[cls] += 1
            found[cls] += hit
        extra += len(keep) - sum(hits)
        all_found += all(hits)
    per_class = {
        c: {"boxes": total[c], "found": found[c], "recall": round(found[c] / total[c], 4)}
        for c in sorted(total)
    }
    n = sum(total.values())
    return {
        "recall": round(sum(found.values()) / n, 4) if n else 0.0,
        "per_class": per_class,
        "frames_all_found": round(all_found / len(frames), 4) if frames else 0.0,
        "extra_detections_per_frame": round(extra / len(frames), 2) if frames else 0.0,
    }


def summarise(
    frames: Sequence[PlayerFrame],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    iou_min: float = 0.5,
) -> dict[str, object]:
    def table(fs: list[PlayerFrame]) -> dict[str, object]:
        return {
            "frames": len(fs),
            "by_threshold": {f"{t:g}": recall(fs, t, iou_min) for t in thresholds},
        }

    out: dict[str, object] = {"iou_min": iou_min, "all": table(list(frames))}
    for s in sorted({f.split for f in frames}):
        out[s] = table([f for f in frames if f.split == s])
    return out
