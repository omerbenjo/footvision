"""`footvision render`: overlay MP4 (ball trail, court lines, rally state) for visual checks."""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from footvision.court import Calibration
from footvision.overlay import GREEN, RED, WHITE, YELLOW, draw_court, draw_label
from footvision.stages.ball import read_ball_parquet
from footvision.stages.base import read_json
from footvision.stages.probe import load_probe
from footvision.video import iter_frames

log = logging.getLogger(__name__)


def _artifact(run_dir: Path, stage: str) -> Path | None:
    meta = run_dir / stage / "_meta.json"
    if not meta.is_file():
        return None
    path = run_dir / stage / str(read_json(meta)["artifact"])
    return path if path.exists() else None


def render_overlay(
    video: Path,
    run_dir: Path,
    out_path: Path,
    trail: int = 20,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> Path:
    probe_path, ball_path = _artifact(run_dir, "probe"), _artifact(run_dir, "ball")
    if probe_path is None or ball_path is None:
        raise FileNotFoundError(f"run `footvision run` first: no probe/ball output in {run_dir}")
    probe = load_probe(probe_path)
    df = read_ball_parquet(ball_path)
    n = int(df["frame"].max()) + 1 if len(df) else 0
    frames = df["frame"].to_numpy(dtype=np.int64)
    ball_vis = np.zeros(n, dtype=bool)
    ball_out = np.zeros(n, dtype=bool)
    ball_xy = np.full((n, 2), np.nan)
    ball_vis[frames] = df["visible"].to_numpy(dtype=bool)
    ball_out[frames] = df["outlier"].to_numpy(dtype=bool)
    ball_xy[frames] = df[["x_px", "y_px"]].to_numpy(dtype=np.float64)
    cal_path = _artifact(run_dir, "court")
    cal = Calibration.model_validate(read_json(cal_path)) if cal_path else None
    rally_path = _artifact(run_dir, "rally")
    rallies = read_json(rally_path)["rallies"] if rally_path else []
    in_play = np.zeros(n + 1, dtype=bool)
    for r in rallies:
        in_play[r["start_frame"] : r["end_frame"] + 1] = True

    fps = probe.fps
    start = int(start_s * fps)
    stop = int(end_s * fps) if end_s is not None else None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = out_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(
        str(raw), cv2.VideoWriter.fourcc(*"mp4v"), fps, (probe.width, probe.height)
    )
    history: deque[tuple[int, int]] = deque(maxlen=trail)
    radius = max(4, probe.height // 120)
    try:
        for i, frame in enumerate(iter_frames(video, start, stop), start=start):
            if cal is not None:
                draw_court(frame, cal)
            visible = i < n and bool(ball_vis[i])
            cur = (round(ball_xy[i, 0]), round(ball_xy[i, 1])) if visible else None
            if cur is not None:
                history.append(cur)
            elif history:
                history.popleft()
            for j, p in enumerate(history):
                alpha = (j + 1) / len(history)
                cv2.circle(frame, p, max(2, int(radius * alpha)), YELLOW, -1, cv2.LINE_AA)
            if cur is not None:
                cv2.circle(frame, cur, radius * 2, GREEN, 2, cv2.LINE_AA)
            elif i < n and ball_out[i]:
                draw_label(frame, "outlier rejected", (20, 120), RED)
            state = "IN_PLAY" if i < len(in_play) and in_play[i] else "-"
            vis = "ball" if visible else "no ball"
            draw_label(frame, f"frame {i}  t={i / fps:7.2f}s  {vis}  {state}", (20, 80), WHITE)
            writer.write(frame)
    finally:
        writer.release()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raw.replace(out_path)
        return out_path
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-preset",
         "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(out_path)],
        check=True,
    )  # fmt: skip
    raw.unlink()
    return out_path
