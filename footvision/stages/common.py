"""Helpers shared by stages: loading upstream artefacts into ready-to-use objects."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from footvision.court import Calibration, CourtMapper
from footvision.stages.base import read_json


def load_calibration(path: Path) -> Calibration:
    return Calibration.model_validate(read_json(path))


def load_mapper(calibration: Path, motion: Path | None) -> CourtMapper:
    cal = load_calibration(calibration)
    checks: list[tuple[int, np.ndarray | None]] = []
    if motion is not None and motion.is_file():
        for c in read_json(motion)["checks"]:
            a = c.get("to_reference")
            checks.append((int(c["frame"]), np.asarray(a, dtype=np.float64) if a else None))
    return CourtMapper(cal, checks)


def px_scale(height: int) -> float:
    """Multiply a pixel threshold expressed at 1080p by this to get video pixels."""
    return height / 1080.0
