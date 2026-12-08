"""`pipeline_version` = hash(config + weights manifest + package version).

Stored with every run and every eval result so numbers are always traceable to the exact
thresholds, weights and code that produced them.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from footvision import __version__
from footvision.config import PipelineConfig
from footvision.weights import manifest_fingerprint


def pipeline_version(config: PipelineConfig, weights_root: Path | None = None) -> str:
    h = hashlib.sha256()
    h.update(config.canonical_json().encode())
    h.update(b"\0")
    h.update(manifest_fingerprint(weights_root).encode())
    h.update(b"\0")
    h.update(__version__.encode())
    return h.hexdigest()[:12]
