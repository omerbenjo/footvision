"""Hard-example mining (spec Phase 1): windows inside rallies where the ball model struggles
(missing, low-confidence, interpolated or outlier detections), ranked for annotation.

Each selected window becomes `clips/<video_id>_<start>.mp4` + a pre-filled
`clips/<video_id>_<start>_ball.csv` + a `.source.json` sidecar naming the source video (the
test-set guard follows it).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from footvision.analytics.clips import cut_clip
from footvision.config import TrainingConfig
from footvision.training.guard import source_sidecar
from footvision.training.preannotate import ball_to_tracknet, write_tracknet_csv
from footvision.video import VideoRef


@dataclass(frozen=True)
class Window:
    start: int
    stop: int  # exclusive
    score: float  # share of hard frames
    hard_frames: int

    def to_json(self) -> dict[str, Any]:
        return {**self.__dict__, "score": round(self.score, 4)}


def hard_mask(ball: pd.DataFrame, low_conf: float) -> pd.Series:
    conf = ball["conf"].fillna(0.0)
    return ~ball["visible"] | ball["interpolated"] | ball["outlier"] | (conf < low_conf)


def rank_windows(
    ball: pd.DataFrame,
    spans: list[tuple[int, int]],
    window: int,
    cfg: TrainingConfig,
) -> list[Window]:
    """Non-overlapping windows inside `spans` (inclusive frame ranges), best first."""
    hard = pd.Series(hard_mask(ball, cfg.hard_low_conf).to_numpy(), index=ball["frame"])
    out: list[Window] = []
    for a, b in spans:
        h = hard.reindex(range(a, b + 1), fill_value=True).to_numpy(bool)
        if len(h) < window:
            if len(h):
                out.append(Window(a, b + 1, float(h.mean()), int(h.sum())))
            continue
        csum = np.concatenate([[0], np.cumsum(h)])
        for s in range(0, len(h) - window + 1, max(1, window // 2)):
            n = int(csum[s + window] - csum[s])
            out.append(Window(a + s, a + s + window, n / window, n))
    out.sort(key=lambda w: -w.score)
    chosen: list[Window] = []
    for w in out:
        if w.score < cfg.hard_min_score or len(chosen) == cfg.hard_max_clips:
            break
        if all(w.stop <= c.start or w.start >= c.stop for c in chosen):
            chosen.append(w)
    return chosen


def cut_raw(video: Path, start: int, stop: int, fps: float, dest: Path) -> Path:
    """Cut [start, stop) with OpenCV frame numbering (the numbering of `ball.parquet`), no
    blur: annotation clips stay private to the annotators."""
    return cut_clip(video, start, stop - 1, fps, NO_BOXES, dest)


NO_BOXES = pd.DataFrame(columns=["frame", "x1", "y1", "x2", "y2"])


def extract(
    ref: VideoRef,
    ball: pd.DataFrame,
    spans: list[tuple[int, int]],
    fps: float,
    cfg: TrainingConfig,
    out_dir: Path,
    cut: bool = True,
) -> dict[str, Any]:
    window = max(1, round(cfg.hard_window_s * fps))
    chosen = rank_windows(ball, spans, window, cfg)
    clips: list[dict[str, Any]] = []
    for w in chosen:
        stem = f"{ref.video_id}_{w.start:07d}"
        csv = write_tracknet_csv(
            ball_to_tracknet(ball, w.start, w.stop), out_dir / "clips" / f"{stem}_ball.csv"
        )
        item: dict[str, Any] = {**w.to_json(), "csv": csv.name}
        if cut:
            clip = cut_raw(ref.path, w.start, w.stop, fps, out_dir / "clips" / f"{stem}.mp4")
            src = {
                "path": str(ref.path.resolve()),
                "fingerprint": ref.fingerprint,
                "start_frame": w.start,
                "stop_frame": w.stop,
            }
            source_sidecar(clip).write_text(json.dumps(src, indent=2) + "\n", encoding="utf-8")
            item["clip"] = clip.name
        clips.append(item)
    summary = {"video_id": ref.video_id, "window_frames": window, "clips": clips}
    (out_dir / "hard_examples.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
