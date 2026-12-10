"""Pose stage plumbing: which frames run, and the parquet round trip (fake estimator)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from footvision.stages.pose import pose_frames, read_pose_index, run_pose, write_pose_parquet
from footvision.video import iter_selected_frames


def _video(path: Path, n: int) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 30.0, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), i * 5, dtype=np.uint8))
    w.release()
    return path


class _FakePose:
    def __init__(self) -> None:
        self.calls: list[float] = []

    def __call__(self, image: np.ndarray, boxes: list[list[float]]) -> np.ndarray:
        self.calls.append(float(image.mean()))
        out = np.zeros((len(boxes), 17, 3))
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            out[i, :, 0], out[i, :, 1], out[i, :, 2] = (x1 + x2) / 2, (y1 + y2) / 2, 0.9
        return out


def test_pose_frames_windows_merge_and_clip() -> None:
    assert pose_frames([[5, 6], [9, 9]], 2, 100) == [3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert pose_frames([[0, 0]], 3, 2) == [0, 1]


def test_iter_selected_frames_exact(tmp_path: Path) -> None:
    v = _video(tmp_path / "v.avi", 20)
    got = [(i, round(float(f.mean()) / 5)) for i, f in iter_selected_frames(v, [12, 3, 3, 7])]
    assert got == [(3, 3), (7, 7), (12, 12)]


def test_run_pose_skips_small_boxes_and_roundtrips(tmp_path: Path) -> None:
    v = _video(tmp_path / "v.avi", 10)
    players = pd.DataFrame(
        [
            (f, pid, x1, 0.0, x1 + 10, h)
            for f in range(10)
            for pid, x1, h in (("A1", 0.0, 40.0), ("B1", 30.0, 10.0))
        ],
        columns=["frame", "player_id", "x1", "y1", "x2", "y2"],
    )
    est = _FakePose()
    df = run_pose(v, players, [2, 4], est, min_bbox_px=24)
    assert len(est.calls) == 2
    assert df["player_id"].tolist() == ["A1", "A1"]  # B1's 10 px box is too small
    idx = read_pose_index(write_pose_parquet(df, tmp_path / "pose.parquet"))
    assert set(idx) == {(2, "A1"), (4, "A1")}
    np.testing.assert_allclose(idx[(2, "A1")][0], [5.0, 20.0, 0.9])
