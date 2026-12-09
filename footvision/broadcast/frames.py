"""Sample a video at a fixed rate through FFmpeg (one decode pass, hardware decode if any)."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


def sample_frames(
    video: Path,
    fps: float,
    size: tuple[int, int],
    start: float = 0.0,
    duration: float | None = None,
) -> Iterator[tuple[float, Image]]:  # pragma: no cover - needs ffmpeg and a video
    """Yield (time in s, BGR frame of `size` = width, height) every 1/`fps` seconds, from
    `start` for `duration` s (default: to the end)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH")
    w, h = size
    window = ["-ss", f"{start:.3f}"] if start > 0 else []
    window += ["-t", f"{duration:.3f}"] if duration is not None else []
    cmd = [ffmpeg, "-v", "error", *window, "-i", str(video), "-vf", f"fps={fps},scale={w}:{h}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]  # fmt: skip
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    n = w * h * 3
    try:
        k = 0
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield start + k / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            k += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def frame_at(video: Path, t: float) -> Image:  # pragma: no cover - needs a video
    """One BGR frame at `t` seconds (OpenCV seek)."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError(f"cannot read {video} at {t:.1f}s")
    return np.asarray(frame, dtype=np.uint8)
