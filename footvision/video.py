"""Video identity and frame reading helpers."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

_EDGE_BYTES = 1 << 20  # hash the first and last MiB + size: cheap for multi-GB files

Frame = NDArray[np.uint8]


@dataclass(frozen=True)
class VideoRef:
    path: Path
    video_id: str
    fingerprint: str


def fingerprint(path: Path) -> str:
    """sha256 over (size, first MiB, last MiB). Identifies a video without reading it all."""
    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with path.open("rb") as f:
        h.update(f.read(_EDGE_BYTES))
        if size > _EDGE_BYTES:
            f.seek(max(size - _EDGE_BYTES, _EDGE_BYTES))
            h.update(f.read(_EDGE_BYTES))
    return h.hexdigest()


def _slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", text).strip("-").lower()
    return slug or "video"


def video_ref(path: Path) -> VideoRef:
    """`video_id` = slug(stem) + 8 hex of the fingerprint, so renamed copies collide safely."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    fp = fingerprint(path)
    return VideoRef(path=path, video_id=f"{_slug(path.stem)}-{fp[:8]}", fingerprint=fp)


def iter_frames(path: Path, start: int = 0, stop: int | None = None) -> Iterator[Frame]:
    """Yield BGR frames [start, stop) in display orientation (OpenCV auto-rotates)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    try:
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        idx = start
        while stop is None or idx < stop:
            ok, frame = cap.read()
            if not ok:
                break
            yield np.asarray(frame, dtype=np.uint8)
            idx += 1
    finally:
        cap.release()


def read_frame(path: Path, index: int) -> Frame:
    for frame in iter_frames(path, start=index, stop=index + 1):
        return frame
    raise ValueError(f"frame {index} out of range for {path}")


def iter_selected_frames(path: Path, frames: Iterable[int]) -> Iterator[tuple[int, Frame]]:
    """Yield (index, BGR frame) for the given frame indices, in increasing order.

    Reads sequentially (grab without decoding the frames that are skipped), which is exact
    for every codec, unlike seeking.
    """
    wanted = sorted(set(frames))
    if not wanted:
        return
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    try:
        idx, k = 0, 0
        while k < len(wanted):
            if not cap.grab():
                break
            if idx == wanted[k]:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield idx, np.asarray(frame, dtype=np.uint8)
                k += 1
            idx += 1
    finally:
        cap.release()
