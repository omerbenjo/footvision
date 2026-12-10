from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from footvision.stages.ball import (
    NET_H,
    NET_W,
    LoadedModel,
    build_batch,
    heatmap_to_point,
    kalman_filter,
    load_tracknet,
    predict_heatmaps,
    read_ball_parquet,
)
from tests.conftest import WEIGHTS


def test_heatmap_to_point_centre_of_mass_largest_blob() -> None:
    heat = np.zeros((NET_H, NET_W), dtype=np.float32)
    heat[100:103, 200:203] = 0.9  # small blob
    heat[50:60, 300:310] = 0.8  # largest blob, centre (304.5, 54.5)
    heat[55, 305] = 0.95
    pt = heatmap_to_point(heat, 0.5, (1.0, 1.0))
    assert pt is not None
    x, y, conf = pt
    assert x == pytest.approx(305.0, abs=0.1) and y == pytest.approx(55.0, abs=0.1)
    assert conf == pytest.approx(0.95)


def test_heatmap_below_threshold_is_not_visible() -> None:
    heat = np.full((NET_H, NET_W), 0.49, dtype=np.float32)
    assert heatmap_to_point(heat, 0.5, (3.75, 3.75)) is None


def test_heatmap_scaled_to_video_pixels() -> None:
    heat = np.zeros((NET_H, NET_W), dtype=np.float32)
    heat[10, 20] = 1.0
    pt = heatmap_to_point(heat, 0.5, (1920 / NET_W, 1080 / NET_H))
    assert pt is not None
    assert pt[0] == pytest.approx(20.5 * 3.75) and pt[1] == pytest.approx(10.5 * 3.75)


def test_build_batch_puts_median_first() -> None:
    seq = np.stack([np.full((NET_H, NET_W, 3), i / 10, dtype=np.float32) for i in range(1, 4)])
    median = np.full((NET_H, NET_W, 3), 0.99, dtype=np.float32)
    x = build_batch([seq], median, "concat")
    assert x.shape == (1, 12, NET_H, NET_W)
    assert float(x[0, 0, 0, 0]) == pytest.approx(0.99)
    assert float(x[0, 3, 0, 0]) == pytest.approx(0.1)
    assert float(x[0, 11, 0, 0]) == pytest.approx(0.3)


def _parabola(n: int, fps: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n) / fps
    return 500 + 400 * t, 800 - 900 * t + 0.5 * 2000 * t**2


def test_kalman_rejects_spike_and_keeps_track() -> None:
    x, y = _parabola(60, 60.0)
    x[30] += 200  # a false detection far off the trajectory
    tr = kalman_filter(x, y, fps=60, height=1080, max_residual_px=25, max_gap_frames=8)
    assert tr.outlier[30] and not tr.visible[30]
    assert tr.visible[:30].all() and tr.visible[31:].all()
    assert math.isfinite(tr.vx[40]) and tr.vx[40] == pytest.approx(400, rel=0.2)


def test_kalman_resets_after_long_gap() -> None:
    x, y = _parabola(80, 60.0)
    x[20:40] = np.nan
    y[20:40] = np.nan
    x[40:] += 600  # ball reappears somewhere else after a long gap: new track, not outliers
    tr = kalman_filter(x, y, fps=60, height=1080, max_residual_px=25, max_gap_frames=8)
    assert not tr.outlier.any()
    assert tr.visible[40:].all()


class _FrameEcho(torch.nn.Module):
    """Fake TrackNet: heatmap k of each window = mean of input frame k (frame id encoded)."""

    def __init__(self, seq_len: int) -> None:
        super().__init__()
        self.seq_len = seq_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        frames = x[:, 3:].reshape(x.shape[0], self.seq_len, 3, NET_H, NET_W).mean(dim=2)
        return frames


def _video(path: Path, n: int) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 36))
    for i in range(n):
        w.write(np.full((36, 64, 3), 10 * i, dtype=np.uint8))
    w.release()
    return path


@pytest.mark.parametrize(("n", "seq_len", "batch"), [(23, 4, 2), (8, 4, 3), (3, 4, 1), (1, 4, 1)])
def test_predict_heatmaps_covers_every_frame_in_order(
    tmp_path: Path, n: int, seq_len: int, batch: int
) -> None:
    model = LoadedModel(_FrameEcho(seq_len), seq_len, "concat", torch.device("cpu"))
    median = np.zeros((NET_H, NET_W, 3), dtype=np.float32)
    out = list(predict_heatmaps(_video(tmp_path / "v.avi", n), model, median, batch))
    assert [i for i, _ in out] == list(range(n))
    values = [float(h.mean()) * 255 for _, h in out]
    np.testing.assert_allclose(values, [10 * i for i in range(n)], atol=3)


def test_fixture_parquet_matches_schema(fixtures_dir: Path) -> None:
    df = read_ball_parquet(fixtures_dir / "eval" / "ball_pred.parquet")
    assert list(df.columns) == [
        "frame",
        "visible",
        "x_px",
        "y_px",
        "vx",
        "vy",
        "is_bounce",
        "court_x",
        "court_y",
        "conf",
        "outlier",
        "interpolated",
    ]


@pytest.mark.weights
def test_real_weights_load_and_run() -> None:
    model = load_tracknet(WEIGHTS, torch.device("cpu"))
    assert (model.seq_len, model.bg_mode) == (8, "concat")
    x = torch.zeros(1, (model.seq_len + 1) * 3, NET_H, NET_W)
    with torch.no_grad():
        y = model.net(x)
    assert tuple(y.shape) == (1, model.seq_len, NET_H, NET_W)
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0
