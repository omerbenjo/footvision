"""Injectable services (overridden in tests): storage, job queue, frame reader, config."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Annotated

import cv2
import numpy as np
from fastapi import Depends
from numpy.typing import NDArray

from footvision.api.jobs import JobQueue, RQQueue
from footvision.api.settings import get_settings
from footvision.api.storage import S3Storage, Storage
from footvision.config import PipelineConfig, load_pipeline_config

FrameReader = Callable[[str, int], NDArray[np.uint8] | None]


@lru_cache
def get_storage() -> Storage:
    return S3Storage(get_settings())


@lru_cache
def get_queue() -> JobQueue:
    return RQQueue(get_settings())


@lru_cache
def get_config() -> PipelineConfig:
    return load_pipeline_config()


def read_frame_url(url: str, index: int) -> NDArray[np.uint8] | None:
    """One frame of a (presigned) video URL; FFmpeg reads only what it needs over HTTP."""
    cap = cv2.VideoCapture(url)
    try:
        if index:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        return np.asarray(frame, dtype=np.uint8) if ok else None
    finally:
        cap.release()


def get_frame_reader() -> FrameReader:
    return read_frame_url


StorageDep = Annotated[Storage, Depends(get_storage)]
QueueDep = Annotated[JobQueue, Depends(get_queue)]
ConfigDep = Annotated[PipelineConfig, Depends(get_config)]
FrameReaderDep = Annotated[FrameReader, Depends(get_frame_reader)]
