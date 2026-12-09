from __future__ import annotations

from pathlib import Path

import pytest

from footvision.weights import (
    ManifestEntry,
    WeightsError,
    pinned_path,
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


def test_pinned_path_checks_sha(tmp_path: Path) -> None:
    w = tmp_path / "ft.pth"
    w.write_bytes(b"fine-tuned")
    assert pinned_path(w, sha256_file(w)) == w
    with pytest.raises(WeightsError, match="sha256 mismatch"):
        pinned_path(w, "0" * 64)
    with pytest.raises(WeightsError, match="not found"):
        pinned_path(tmp_path / "missing.pth", "0" * 64)


def test_players_weights_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from footvision.config import PlayersConfig, load_pipeline_config
    from footvision.stages import players

    base = load_pipeline_config().players.model_dump()
    with pytest.raises(ValueError, match="go together"):
        PlayersConfig(**{**base, "weights_sha256": None})
    w = tmp_path / "players_ft" / "ft.pth"
    w.parent.mkdir()
    w.write_bytes(b"fine-tuned")
    monkeypatch.setattr(players, "weights_dir", lambda: tmp_path)
    cfg = PlayersConfig(
        **{**base, "weights_file": "players_ft/ft.pth", "weights_sha256": sha256_file(w)}
    )
    assert players.detector_weights(cfg) == w
    coco = PlayersConfig(**{**base, "weights_file": None, "weights_sha256": None})
    assert players.detector_weights(coco, verify=False).parent == tmp_path
