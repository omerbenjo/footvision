"""Synthetic scene for tests: a known camera behind the near baseline, people and a ball
in court metres projected to 1080p pixels. Stages downstream of the models are tested on
data generated here, so the expected answer is known exactly."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from footvision.court import Calibration, CourtClicks, CourtMapper, calibrate, court_corners_m

W, H = 1920, 1080
S = 8.5
NET_H = 2.2
FPS = 60.0
CAM_HEIGHT = 3.0


@dataclass(frozen=True)
class Camera:
    k: np.ndarray
    rvec: np.ndarray
    t: np.ndarray

    def project(self, pts3: np.ndarray) -> np.ndarray:
        img, _ = cv2.projectPoints(
            np.asarray(pts3, dtype=np.float64).reshape(-1, 3),
            self.rvec,
            self.t,
            self.k,
            np.zeros(5),
        )
        return np.asarray(img.reshape(-1, 2), dtype=np.float64)


def camera(height: float = CAM_HEIGHT) -> Camera:
    """Phone on a tripod 5 m behind the near baseline, centred, looking down the court."""
    f = 1000.0
    k = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    center = np.array([S / 2, -5.0, height])
    target = np.array([S / 2, S * 1.1, 0.0])
    fwd = (target - center) / np.linalg.norm(target - center)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    r = np.vstack([right, down, fwd])
    rvec, _ = cv2.Rodrigues(r)
    return Camera(k, rvec, -r @ center)


def calibration(cam: Camera | None = None) -> Calibration:
    cam = cam or camera()
    corners = cam.project(np.hstack([court_corners_m(S), np.zeros((4, 1))]))
    net = cam.project(np.array([[-0.5, S, NET_H], [S + 0.5, S, NET_H]]))
    clicks = CourtClicks(
        frame_index=0,
        image_size=(W, H),
        size_m=S,
        corners_px=[(float(x), float(y)) for x, y in corners],
        net_top_px=[(float(x), float(y)) for x, y in net],
    )
    return calibrate(clicks, NET_H)


def mapper() -> CourtMapper:
    return CourtMapper(calibration())


def person_box(cam: Camera, x: float, y: float, height: float = 1.8) -> list[float]:
    """Pixel bbox of an upright 0.5 m wide person whose feet are at court (x, y)."""
    pts = np.array(
        [[x - 0.25, y, 0.0], [x + 0.25, y, 0.0], [x - 0.25, y, height], [x + 0.25, y, height]]
    )
    px = cam.project(pts)
    return [
        float(px[:, 0].min()),
        float(px[:, 1].min()),
        float(px[:, 0].max()),
        float(px[:, 1].max()),
    ]


# COCO-17 keypoint heights (m) for an upright standing person, and lateral offsets.
_KP = {
    0: (0.0, 1.70),  # nose
    1: (-0.03, 1.74),
    2: (0.03, 1.74),
    3: (-0.08, 1.72),
    4: (0.08, 1.72),
    5: (-0.20, 1.48),  # shoulders
    6: (0.20, 1.48),
    7: (-0.25, 1.18),
    8: (0.25, 1.18),
    9: (-0.27, 0.92),
    10: (0.27, 0.92),
    11: (-0.12, 0.95),  # hips
    12: (0.12, 0.95),
    13: (-0.12, 0.50),  # knees
    14: (0.12, 0.50),
    15: (-0.12, 0.08),  # ankles
    16: (0.12, 0.08),
}


def skeleton_3d(x: float, y: float, kick: str | None = None) -> np.ndarray:
    """(17, 3) court-metre keypoints. `kick='right'` raises the right ankle to 0.9 m forward,
    `kick='shark'` raises it above the head."""
    pts = np.array([[x + dx, y, z] for dx, z in (_KP[i] for i in range(17))], dtype=np.float64)
    if kick == "right":
        pts[16] = [x + 0.12, y + 0.5, 0.9]
        pts[14] = [x + 0.12, y + 0.3, 0.75]
    elif kick == "shark":
        pts[16] = [x + 0.12, y + 0.4, 2.0]
        pts[14] = [x + 0.12, y + 0.3, 1.5]
    return pts


def skeleton_px(cam: Camera, x: float, y: float, kick: str | None = None) -> np.ndarray:
    """(17, 3) pixel keypoints with confidence 0.9."""
    px = cam.project(skeleton_3d(x, y, kick))
    return np.hstack([px, np.full((17, 1), 0.9)])


# ----------------------------------------------------------------------------- ball
G = np.array([0.0, 0.0, -9.81])
BALL_R = 0.11


def flight(p0: tuple[float, float, float], p1: tuple[float, float, float], t: float) -> np.ndarray:
    """Projectile from p0 to p1 in `t` seconds, sampled at FPS (both ends included)."""
    a, b = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    v0 = (b - a - 0.5 * G * t**2) / t
    ts = np.arange(0, round(t * FPS) + 1) / FPS
    return np.asarray(a + np.outer(ts, v0) + 0.5 * np.outer(ts**2, G), dtype=np.float64)


def rest(p: tuple[float, float, float], seconds: float) -> np.ndarray:
    return np.tile(np.asarray(p, dtype=np.float64), (round(seconds * FPS), 1))


def hidden(seconds: float) -> np.ndarray:
    return np.full((round(seconds * FPS), 3), np.nan)


def ball_table(pts3: np.ndarray, cam: Camera | None = None) -> pd.DataFrame:
    """ball.parquet-like table for a 3-D trajectory (NaN rows = not visible)."""
    cam = cam or camera()
    n = len(pts3)
    vis = np.isfinite(pts3).all(axis=1)
    px = np.full((n, 2), np.nan)
    if vis.any():
        px[vis] = cam.project(pts3[vis])
    vx = np.full(n, np.nan)
    vy = np.full(n, np.nan)
    for a, b in _runs(vis):
        if b - a >= 2:
            vx[a:b] = np.gradient(px[a:b, 0]) * FPS
            vy[a:b] = np.gradient(px[a:b, 1]) * FPS
        else:
            vx[a:b] = vy[a:b] = 0.0
    return pd.DataFrame(
        {
            "frame": np.arange(n, dtype=np.int64),
            "visible": vis,
            "x_px": px[:, 0],
            "y_px": px[:, 1],
            "vx": vx,
            "vy": vy,
            "is_bounce": np.zeros(n, dtype=bool),
            "court_x": np.full(n, np.nan),
            "court_y": np.full(n, np.nan),
            "conf": np.where(vis, 0.9, np.nan),
            "outlier": np.zeros(n, dtype=bool),
            "interpolated": np.zeros(n, dtype=bool),
        }
    )


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(padded)
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def players_table(positions: dict[str, tuple[float, float]], n: int) -> pd.DataFrame:
    """Static players: frame, player_id, team, cx, cy for `n` frames."""
    rows = [(f, pid, pid[0], x, y) for f in range(n) for pid, (x, y) in positions.items()]
    return pd.DataFrame(rows, columns=["frame", "player_id", "team", "cx", "cy"])


STANDARD_PLAYERS = {"A1": (2.5, 3.0), "A2": (6.0, 5.0), "B1": (2.5, 13.0), "B2": (6.0, 12.0)}
