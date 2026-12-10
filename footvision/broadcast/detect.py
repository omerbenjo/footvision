"""Players and ball on the live main-camera footage of each point (automatic tagging, step 2).

The fine-tuned RF-DETR player (ADR-0030) and ball (ADR-0035) detectors run on every
`detect_fps` frame of a point's live stretches (`shots.apply_shots`). Overlays (webcam,
logos, scoreboard) are blacked out first. Thresholds are kept low here: filtering (crowd,
referee, the ball in the webcam) belongs to tracking, which sees time.

One JSON file per point under `outputs/<id>/broadcast/detections/`, so a long run can stop
and resume.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from footvision.config import Box

Image = NDArray[np.uint8]
Detect = Callable[[Sequence[Image]], list[tuple[NDArray[np.float64], NDArray[np.float64]]]]


def mask_frame(frame: Image, masks: Iterable[Box], scale: tuple[float, float]) -> Image:
    """A copy of `frame` with each mask box (layout pixels, scaled by `scale`) set to black."""
    out = frame.copy()
    sx, sy = scale
    for x1, y1, x2, y2 in masks:
        out[int(y1 * sy) : int(np.ceil(y2 * sy)), int(x1 * sx) : int(np.ceil(x2 * sx))] = 0
    return out


def boxes(xyxy: NDArray[np.float64], conf: NDArray[np.float64], top: int) -> list[list[float]]:
    """Up to `top` boxes as [x1, y1, x2, y2, conf], best first, pixels to 0.1."""
    order = np.argsort(-conf)[:top]
    return [[*(round(float(v), 1) for v in xyxy[k]), round(float(conf[k]), 3)] for k in order]


def point_file(base: Path, point: dict[str, Any]) -> Path:
    return base / f"{point['set_no']}-{point['number']}.json"


def detect_frames(
    frames: Iterable[tuple[float, Image]],
    players: Detect,
    ball: Detect,
    masks: Sequence[Box],
    scale: tuple[float, float],
    batch: int,
    top: tuple[int, int],
) -> list[dict[str, Any]]:
    """Per frame: time, player boxes and ball boxes (see `boxes`)."""
    out: list[dict[str, Any]] = []
    buf: list[tuple[float, Image]] = []

    def flush() -> None:
        images = [mask_frame(f, masks, scale) for _, f in buf]
        for (t, _), (pb, pc), (bb, bc) in zip(buf, players(images), ball(images), strict=True):
            out.append(
                {"t": round(t, 3), "players": boxes(pb, pc, top[0]), "ball": boxes(bb, bc, top[1])}
            )
        buf.clear()

    for item in frames:
        buf.append(item)
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    return out
