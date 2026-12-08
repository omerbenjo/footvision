"""Project-root discovery so configs, weights and outputs resolve the same way from any cwd."""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path

_MARKER = Path("configs") / "pipeline.yaml"


@cache
def project_root() -> Path:
    """Return the FootVision project root.

    Order: $FOOTVISION_ROOT, then the first ancestor of the cwd that contains
    `configs/pipeline.yaml`, then the source checkout this package lives in, then the cwd.
    """
    env = os.environ.get("FOOTVISION_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / _MARKER).is_file():
            return candidate
    source_root = Path(__file__).resolve().parents[1]
    if (source_root / _MARKER).is_file():
        return source_root
    return cwd


def weights_dir() -> Path:
    return project_root() / "weights"


def outputs_dir() -> Path:
    return project_root() / "outputs"


def vendor_dir() -> Path:
    return project_root() / "vendor" / "beach_volley_vision"
