"""Test-set guard: the eval videos are never trained on (spec), not even as clips or copies."""

from __future__ import annotations

import json
from pathlib import Path

from footvision.evaluation.manifest import (
    EvalManifest,
    LeakedTestVideoError,
    assert_not_in_test_set,
    resolve_relative,
)
from footvision.video import fingerprint


def source_sidecar(clip: Path) -> Path:
    """`<clip>.source.json`: written next to every clip we cut, names the source video."""
    return clip.with_name(clip.name + ".source.json")


def test_fingerprints(manifest: EvalManifest, base: Path) -> dict[str, str]:
    """fingerprint -> test entry id, for test videos present on disk."""
    out: dict[str, str] = {}
    for e in manifest.videos:
        if e.video is None:
            continue
        p = resolve_relative(base, e.video)
        if p.is_file():
            out[fingerprint(p)] = e.id
    return out


def check_training_video(
    video: Path, manifest: EvalManifest, base: Path, test_fps: dict[str, str] | None = None
) -> str:
    """Raise LeakedTestVideoError if `video` (or the video it was cut from) is a test video.
    Returns the video's fingerprint."""
    assert_not_in_test_set(video, manifest, base)
    fps = test_fingerprints(manifest, base) if test_fps is None else test_fps
    fp = fingerprint(video)
    if fp in fps:
        raise LeakedTestVideoError(f"{video} is a copy of test video {fps[fp]}; never train on it")
    side = source_sidecar(video)
    if side.is_file():
        src = json.loads(side.read_text(encoding="utf-8"))
        if src.get("fingerprint") in fps:
            raise LeakedTestVideoError(
                f"{video} was cut from test video {fps[src['fingerprint']]}; never train on it"
            )
        if src.get("path"):
            assert_not_in_test_set(Path(src["path"]), manifest, base)
    return fp
