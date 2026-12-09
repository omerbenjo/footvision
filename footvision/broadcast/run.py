"""`footvision broadcast points`: one pass over a broadcast -> points.json (+ CSV template)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from footvision.broadcast.points import build_points, points_report
from footvision.broadcast.scoreboard import (
    DigitReader,
    Image,
    ScoreboardReader,
    ScoreFrame,
    stable_states,
)
from footvision.broadcast.transitions import thumb_mask, wipe_colours, wipe_episodes, wipe_fraction
from footvision.config import BroadcastConfig, BroadcastFile


def thumbnail(frame: Image, width: int) -> Image:
    h, w = frame.shape[:2]
    size = (width, max(1, round(h * width / w)))
    return np.asarray(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)


def read_timeline(
    frames: Iterable[tuple[float, Image]],
    layout: BroadcastFile,
    reference: Image,
    wipe_examples: list[Image],
    reader: DigitReader,
    cfg: BroadcastConfig,
    progress: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """The per-frame readings (the slow part): scoreboard and wipe share for every frame."""
    board = ScoreboardReader(layout.scoreboard, reference, reader, cfg)
    examples = [thumbnail(f, cfg.thumb_width) for f in wipe_examples]
    keep = thumb_mask(examples[0].shape[:2], layout.masks, layout.frame_size)
    colours = wipe_colours(examples, keep, cfg)
    scores: list[ScoreFrame] = []
    fractions: list[float] = []
    for t, frame in frames:
        scores.append(board.read(t, frame))
        fractions.append(wipe_fraction(thumbnail(frame, cfg.thumb_width), colours, keep, cfg))
        if progress is not None:
            progress(t)
    return {
        "ocr_calls": board.ocr_calls,
        "wipe_colours_bgr": colours.round().tolist(),
        "frames": [
            [f.t, f.visible, *f.points, *f.sets, w] for f, w in zip(scores, fractions, strict=True)
        ],
    }


def analyse_timeline(timeline: dict[str, Any], cfg: BroadcastConfig) -> dict[str, Any]:
    """States, wipes and points from `read_timeline`'s output (fast; re-run after tuning)."""
    rows = timeline["frames"]
    scores = [ScoreFrame(r[0], bool(r[1]), (r[2], r[3]), (r[4], r[5])) for r in rows]
    states = stable_states(scores, cfg)
    wipes = wipe_episodes([r[0] for r in rows], [r[6] for r in rows], cfg)
    points, ignored = build_points(states, wipes, cfg)
    return {
        "frames": len(rows),
        "ocr_calls": timeline["ocr_calls"],
        "wipe_colours_bgr": timeline["wipe_colours_bgr"],
        "states": len(states),
        **points_report(points, ignored, wipes),
    }


def analyse(
    frames: Iterable[tuple[float, Image]],
    layout: BroadcastFile,
    reference: Image,
    wipe_examples: list[Image],
    reader: DigitReader,
    cfg: BroadcastConfig,
) -> dict[str, Any]:
    return analyse_timeline(
        read_timeline(frames, layout, reference, wipe_examples, reader, cfg), cfg
    )


def run_timeline(
    video: Path, layout: BroadcastFile, cfg: BroadcastConfig
) -> dict[str, Any]:  # pragma: no cover
    from footvision.broadcast.frames import frame_at, sample_frames
    from footvision.broadcast.scoreboard import RapidDigitReader

    reference = frame_at(video, layout.reference_s)
    examples = [frame_at(video, t) for t in layout.wipe_examples_s]
    last = [0.0]

    def progress(t: float) -> None:
        if t - last[0] >= 300:
            last[0] = t
            print(f"  {int(t // 60)} min", flush=True)

    frames = sample_frames(video, cfg.sample_fps, layout.frame_size)
    return read_timeline(frames, layout, reference, examples, RapidDigitReader(), cfg, progress)
