"""Insight clips: cut with FFmpeg, every person who is not a player blurred (spec privacy).

Frames are read with OpenCV, bystander boxes from `others.parquet` (nearest detection
within `HOLD_FRAMES`) are Gaussian-blurred, and the frames are piped to FFmpeg (H.264,
yuv420p, faststart) so the browser can play them.
"""

from __future__ import annotations

import itertools
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from footvision.video import iter_frames

HOLD_FRAMES = 4  # detections run every few frames: reuse a box this many frames
BLUR_PAD = 0.15


class ClipError(RuntimeError):
    pass


def boxes_at(others: pd.DataFrame, frame: int) -> NDArray[np.float64]:
    near = others[(others["frame"] - frame).abs() <= HOLD_FRAMES]
    if near.empty:
        return np.zeros((0, 4))
    best = near.loc[(near["frame"] - frame).abs().groupby(near["frame"]).idxmin()]
    nearest = int(best.iloc[int((best["frame"] - frame).abs().to_numpy().argmin())]["frame"])
    return near[near["frame"] == nearest][["x1", "y1", "x2", "y2"]].to_numpy(np.float64)


def blur_boxes(frame: NDArray[np.uint8], boxes: NDArray[np.float64]) -> NDArray[np.uint8]:
    h, w = frame.shape[:2]
    out = frame.copy()
    for x1, y1, x2, y2 in boxes:
        px, py = (x2 - x1) * BLUR_PAD, (y2 - y1) * BLUR_PAD
        a, b = max(0, int(x1 - px)), max(0, int(y1 - py))
        c, d = min(w, int(x2 + px)), min(h, int(y2 + py))
        if c - a < 2 or d - b < 2:
            continue
        k = max(15, (max(c - a, d - b) // 3) | 1)
        out[b:d, a:c] = cv2.GaussianBlur(out[b:d, a:c], (k, k), 0)
    return np.asarray(out, dtype=np.uint8)


def cut_clip(
    video: Path, start: int, end: int, fps: float, others: pd.DataFrame, dest: Path
) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ClipError("ffmpeg not found on PATH")
    frames = iter_frames(video, start, end + 1)
    first = next(frames, None)
    if first is None:
        raise ClipError(f"no frames in [{start}, {end}]")
    h, w = first.shape[:2]
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(dest),
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i, frame in enumerate(itertools.chain([first], frames)):
            proc.stdin.write(blur_boxes(frame, boxes_at(others, start + i)).tobytes())
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode() if proc.stderr else ""
    if proc.wait() != 0:
        raise ClipError(f"ffmpeg failed: {err.strip()[:300]}")
    return dest
