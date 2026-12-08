from __future__ import annotations

from pathlib import Path

import pytest

from footvision.weights import (
    ManifestEntry,
    WeightsError,
    read_manifest,
    sha256_file,
    verified_path,
    write_manifest,
)


def _entry(path: Path, sha: str) -> ManifestEntry:
    return ManifestEntry(path.name, "hf://x/y", "rev", sha, path.stat().st_size, "MIT", "now")


def test_verified_path_checks_sha(tmp_path: Path) -> None:
    w = tmp_path / "m.pt"
    w.write_bytes(b"weights")
    write_manifest({w.name: _entry(w, sha256_file(w))}, tmp_path)
    assert verified_path(w) == w
    assert read_manifest(tmp_path)[w.name].sha256 == sha256_file(w)
    w.write_bytes(b"tampered")
    with pytest.raises(WeightsError, match="sha256 mismatch"):
        verified_path(w)


def test_unlisted_weights_refused(tmp_path: Path) -> None:
    w = tmp_path / "m.pt"
    w.write_bytes(b"x")
    with pytest.raises(WeightsError, match="not listed"):
        verified_path(w)
    with pytest.raises(WeightsError, match="not found"):
        verified_path(tmp_path / "missing.pt")
