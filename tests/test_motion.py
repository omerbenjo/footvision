"""Camera-motion detection, per-frame court mapping and court-geometry helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from footvision.court import CourtMapper, apply_h, distance_to_lines, inside_court
from footvision.stages.ball import FilteredTrack, fill_gaps
from footvision.stages.motion import detect_motion
from tests import synth


def _texture(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (synth.H // 8, synth.W // 8), dtype=np.uint8)
    img = cv2.resize(small, (synth.W, synth.H), interpolation=cv2.INTER_NEAREST)
    return np.asarray(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), dtype=np.uint8)


def _video(path: Path, n: int, shift_from: int, shift: tuple[float, float]) -> Path:
    base = _texture()
    w = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 30.0, (synth.W, synth.H))
    m = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    moved = cv2.warpAffine(base, m, (synth.W, synth.H), borderMode=cv2.BORDER_REFLECT)
    for i in range(n):
        w.write(base if i < shift_from else moved)
    w.release()
    return path


def test_detect_motion_flags_shift_and_recovers_transform(tmp_path: Path) -> None:
    cal = synth.calibration()
    video = _video(tmp_path / "v.avi", 90, shift_from=45, shift=(12.0, -6.0))
    checks = detect_motion(video, cal, every=15, max_shift_px=3.0)
    assert [c.frame for c in checks] == [0, 15, 30, 45, 60, 75]
    assert [c.moved for c in checks] == [False, False, False, True, True, True]
    moved = checks[3]
    assert moved.median_shift_px is not None and abs(moved.median_shift_px - 13.4) < 1.0
    a = np.asarray(moved.to_reference)
    # A point seen at (500, 400) after the shift was at (488, 406) in the calibration frame.
    back = apply_h(a, np.array([[500.0, 400.0]]))[0]
    np.testing.assert_allclose(back, [488.0, 406.0], atol=0.5)

    mapper = CourtMapper(
        cal, [(c.frame, np.asarray(c.to_reference) if c.moved else None) for c in checks]
    )
    foot0 = apply_h(cal.h_inv(), np.array([[3.0, 4.0]]))[0]  # pixel of court (3, 4) before
    foot1 = foot0 + np.array([12.0, -6.0])  # same ground point after the camera moved
    np.testing.assert_allclose(mapper.to_court_point(10, tuple(foot0)), (3.0, 4.0), atol=1e-6)
    np.testing.assert_allclose(mapper.to_court_point(50, tuple(foot1)), (3.0, 4.0), atol=0.05)
    both = mapper.to_court(np.array([10, 50]), np.vstack([foot0, foot1]))
    np.testing.assert_allclose(both, [[3.0, 4.0], [3.0, 4.0]], atol=0.05)


def test_court_geometry_helpers() -> None:
    s = 8.5
    pts = np.array([[4.0, 4.0], [-1.0, 3.0], [4.25, 0.2], [9.0, 18.0]])
    assert inside_court(pts, s).tolist() == [True, False, True, False]
    assert inside_court(pts, s, margin_m=1.0).tolist() == [True, True, True, True]
    np.testing.assert_allclose(distance_to_lines(pts, s), [4.0, 1.0, 0.2, np.hypot(0.5, 1.0)])


def test_fill_gaps_recovers_parabola() -> None:
    fps = 60.0
    t = np.arange(40, dtype=np.float64)
    x = 100 + 5 * t
    y = 800 - 30 * t + 0.6 * t**2
    vis = np.ones(40, dtype=bool)
    vis[18:24] = False  # 6-frame gap
    vis[30:40] = False  # trailing gap: no right side, stays empty
    track = FilteredTrack(
        vis,
        np.where(vis, x, np.nan),
        np.where(vis, y, np.nan),
        np.zeros(40),
        np.zeros(40),
        np.zeros(40, dtype=bool),
    )
    out = fill_gaps(track, max_gap_frames=8, fps=fps)
    assert out.interpolated is not None
    assert out.interpolated[18:24].all() and not out.interpolated[30:].any()
    np.testing.assert_allclose(out.x[18:24], x[18:24], atol=1e-6)
    np.testing.assert_allclose(out.y[18:24], y[18:24], atol=1e-6)
    np.testing.assert_allclose(out.vy[20], (-30 + 1.2 * 20) * fps, atol=1e-6)
    short = fill_gaps(track, max_gap_frames=4, fps=fps)
    assert short.interpolated is not None and not short.interpolated.any()
