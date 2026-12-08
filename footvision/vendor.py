"""Load modules from the pinned upstream submodule (`vendor/beach_volley_vision`) by file path.

The upstream code is never edited. It uses bare imports (`from model import TrackNet`,
`from events.rally_detector import ...`) that assume its own directories are on sys.path, so
instead of polluting sys.path with generic names like `model` and `pipeline`, each file we
reuse is loaded under a private, unique module name (`_bvv_<path>`). Only self-contained
upstream files (no cross-module bare imports at import time) are loaded this way.
"""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

from footvision.paths import vendor_dir

UPSTREAM_COMMIT = "5cb306d14e56d6a8a2af2e509b02ee204b3830f9"


class VendorError(RuntimeError):
    pass


def load(relpath: str) -> ModuleType:
    """Import `vendor/beach_volley_vision/<relpath>` as a private module (cached)."""
    name = "_bvv_" + relpath.removesuffix(".py").replace("/", "_").replace("-", "_")
    if name in sys.modules:
        return sys.modules[name]
    path = vendor_dir() / relpath
    if not path.is_file():
        raise VendorError(
            f"upstream file missing: {path}. Run `git submodule update --init --recursive`."
        )
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise VendorError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise
    return module


def tracknet_model() -> ModuleType:
    """TrackNetV3 network definition (upstream `TrackNetV3/model.py`, MIT)."""
    return load("TrackNetV3/model.py")


def ball_postprocess() -> ModuleType:
    """Gravity-aware Kalman ball tracker (upstream `pipeline/postprocess.py`)."""
    return load("pipeline/postprocess.py")


def ball_inference() -> ModuleType:
    """Median background helper (upstream `pipeline/inference.py`)."""
    return load("pipeline/inference.py")


def rally_detector() -> ModuleType:
    """Ball-visibility rally state machine (upstream `pipeline/events/rally_detector.py`)."""
    return load("pipeline/events/rally_detector.py")
