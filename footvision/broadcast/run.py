"""`footvision broadcast points`: one pass over a broadcast -> points.json (+ CSV template)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from footvision.broadcast.digits import DIGIT_SIZE, CropRead, DigitTemplates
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

DIGIT_SHAPE = (DIGIT_SIZE[1], DIGIT_SIZE[0])  # rows, columns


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
    """The per-frame readings (the slow part): scoreboard and wipe share for every frame.
    Row: t, visible, points a, b, sets a, b, wipe share, CropRead ids (points a, b, sets a, b).
    "crops" holds the CropReads; it is not JSON (`save_crops`)."""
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
            [f.t, f.visible, *f.points, *f.sets, w, *f.crops]
            for f, w in zip(scores, fractions, strict=True)
        ],
        "crops": board.crops,
    }


def save_crops(path: Path, crops: list[CropRead]) -> None:
    """Digit shapes and OCR answers of every read crop (npz, a few MB per match)."""
    shapes = [d for c in crops for d in c.digits]
    np.savez_compressed(
        path,
        shapes=np.asarray(shapes, np.uint8).reshape(len(shapes), *DIGIT_SHAPE),
        n_digits=np.asarray([len(c.digits) for c in crops], np.int64),
        text=np.asarray([c.text for c in crops], dtype=str),
        conf=np.asarray([c.conf for c in crops], np.float64),
    )


def load_crops(path: Path) -> list[CropRead]:
    with np.load(path) as z:
        shapes, counts, texts, confs = z["shapes"], z["n_digits"], z["text"], z["conf"]
    ends = np.cumsum(counts)
    return [
        CropRead(list(shapes[end - n : end]), str(text), float(conf))
        for n, end, text, conf in zip(counts, ends, texts, confs, strict=True)
    ]


def relabel(
    timeline: dict[str, Any], crops: list[CropRead], cfg: BroadcastConfig
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Re-read every frame's numbers with digit templates learnt from this broadcast's
    confident OCR reads (ADR-0034). Without any template the OCR values stay."""
    templates = DigitTemplates.fit(crops, cfg)
    if not len(templates.labels):
        return timeline, {"digit_reader": "ocr"}
    values = [templates.number(c.digits) for c in crops]
    rows = []
    for r in timeline["frames"]:
        ids = r[7:11]
        if len(ids) == 4 and r[1]:
            pa, pb, sa, sb = (values[i] if i >= 0 else None for i in ids)
            r = [r[0], r[1], pa, pb, sa, sb, *r[6:]]
        rows.append(r)
    info = {"digit_reader": "templates", "template_digits": templates.counts()}
    return {**timeline, "frames": rows}, info


def analyse_timeline(
    timeline: dict[str, Any], cfg: BroadcastConfig, crops: list[CropRead] | None = None
) -> dict[str, Any]:
    """States, wipes and points from `read_timeline`'s output (fast; re-run after tuning).
    With the crops, numbers are re-read with digit templates first (`relabel`)."""
    info: dict[str, Any] = {"digit_reader": "ocr"}
    if crops:
        timeline, info = relabel(timeline, crops, cfg)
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
        **info,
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
    timeline = read_timeline(frames, layout, reference, wipe_examples, reader, cfg)
    return analyse_timeline(timeline, cfg, timeline["crops"])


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
