from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from footvision.broadcast.pano import (
    Features,
    apply,
    canvas_of,
    court_from_corners,
    load_frames,
    load_seconds,
    overlay_mask,
    plausible,
    register_frames,
    register_seconds,
    save_frames,
    save_seconds,
)


def shift(dx: float) -> np.ndarray:
    return np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1]], np.float64)


def feat(x: float) -> Features:
    """A fake frame whose 'content' is its pan position x."""
    return Features(np.array([[x, 0.0]], np.float32), None)


def pos(f: Features) -> float:
    return float(f.points[0, 0])


def near_match(limit: float):  # type: ignore[no-untyped-def]
    """Frames overlap (match) when their pans differ by at most `limit`: H maps a -> b."""

    def match(a: Features, b: Features) -> np.ndarray | None:
        d = pos(a) - pos(b)
        return shift(d) if abs(d) <= limit else None

    return match


def test_overlay_mask_scales_to_registration_size() -> None:
    m = overlay_mask([(0, 0, 192, 108)], (1920, 1080))
    assert m.shape == (540, 960)
    assert m[:54, :96].max() == 0 and m[54:, :].min() == 255 and m[:, 96:].min() == 255


def test_plausible() -> None:
    assert plausible(np.eye(3))
    assert not plausible(np.diag([0.01, 0.01, 1.0]))  # tiny
    assert not plausible(np.array([[1, 0, 0], [0, 1, 0], [-0.002, 0, 1.0]]))  # folds over


def test_register_seconds_chains_through_previous_and_keyframes() -> None:
    xs = {0: 0.0, 1: 50.0, 2: 100.0, 3: 150.0, 4: 200.0, 10: 120.0}  # pan per second
    feats = {s: feat(x) for s, x in xs.items()}
    hs = register_seconds([(0, 5), (10, 11)], 0, feats.get, near_match(60.0))
    assert set(hs) == {0, 1, 2, 3, 4, 10}
    for s, x in xs.items():  # second -> reference = shift by its pan
        assert hs[s][0, 2] == pytest.approx(x)
    # 10 starts a new run (no previous second) and is too far from the reference: found
    # through the keyframe at 2 (registered through the previous second)
    with pytest.raises(ValueError):
        register_seconds([(0, 1)], 5, feats.get, near_match(60.0))


def test_register_frames_nearest_second_else_previous_frame() -> None:
    seconds = {0: shift(0.0), 1: shift(100.0)}
    sec = {0: feat(0.0), 1: feat(100.0)}
    frames = [(0.0, 0.0), (0.4, 40.0), (0.5, 50.0), (0.6, 60.0), (2.5, 75.0)]
    ts, hs = register_frames(((t, np.full((1, 1), x, np.uint8)) for t, x in frames), seconds,
                             sec.__getitem__, lambda g: feat(float(g[0, 0])),
                             near_match(45.0))  # fmt: skip
    assert ts == [0.0, 0.4, 0.5, 0.6, 2.5]
    got = [None if h is None else h[0, 2] for h in hs]
    # 0.5 is 50 from both seconds: no direct match, chained through the frame at 0.4
    assert got == pytest.approx([0.0, 40.0, 50.0, 60.0, 75.0])


def test_court_from_corners_maps_the_corners() -> None:
    corners = [(100, 400), (800, 420), (700, 200), (200, 190)]
    h = court_from_corners(corners)
    got = apply(h, corners)
    assert got == pytest.approx(np.array([[-1, 0], [1, 0], [1, 1], [-1, 1]]), abs=1e-6)


def test_frames_and_seconds_round_trip(tmp_path: Path) -> None:
    save_frames(tmp_path / "f.npz", [1.0, 1.1, 1.2], [np.eye(3), None, shift(3.0)])
    got = load_frames(tmp_path / "f.npz")
    assert sorted(got) == [1.0, 1.2] and got[1.2][0, 2] == 3.0
    save_seconds(tmp_path / "s.npz", 7, {7: np.eye(3), 9: shift(2.0)})
    ref, hs = load_seconds(tmp_path / "s.npz")
    assert ref == 7 and sorted(hs) == [7, 9] and hs[9][0, 2] == 2.0


def test_canvas_holds_the_warped_frames() -> None:
    t, size = canvas_of([np.eye(3), shift(500.0)])
    assert t[0, 2] == pytest.approx(0.0, abs=20) and t[1, 2] == pytest.approx(0.0, abs=10)
    assert 1400 <= size[0] <= 1460 and 530 <= size[1] <= 540
