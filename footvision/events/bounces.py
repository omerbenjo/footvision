"""Ball landings (spec "Ball tracking" step 5).

A bounce is a frame where the ball's downward image velocity (y grows downwards) stops or
flips at once, the lowest point of the local trajectory, and not near any player's feet
(a kick close to the sand looks the same). A contact in the air (ball dropping onto a chest,
then rising) has the same image signature, so two plausibility checks are added (ADR-0024):
the ball pixel is not on a player's bbox, and the mapped landing is within
`bounce_max_out_m` of the court. A bounce gets a court position through H: at the
moment of landing the ball is on the sand, so the ground-plane homography is valid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from footvision.court import CourtMapper, inside_court

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class BounceParams:
    fps: float
    min_down_speed_mps: float
    max_after_ratio: float
    k: int
    nms_s: float
    min_player_dist_m: float
    radius_m: float = 0.0  # ball centre height at landing
    size_m: float = 8.5
    max_out_m: float = 3.0
    bbox_margin: float = 0.1


@dataclass(frozen=True)
class Bounce:
    frame: int
    court_xy: tuple[float, float]
    down_speed_mps: float
    player_dist_m: float | None  # nearest player's feet; None if no players known


def _nearest_player_dist(
    players: pd.DataFrame | None, frame: int, xy: tuple[float, float], fps: float
) -> float | None:
    """Distance (m) from `xy` to the nearest player's feet within +-0.1 s of `frame`."""
    if players is None or players.empty:
        return None
    win = max(1, round(0.1 * fps))
    near = players[(players["frame"] >= frame - win) & (players["frame"] <= frame + win)]
    if near.empty:
        return None
    d = np.hypot(near["cx"].to_numpy() - xy[0], near["cy"].to_numpy() - xy[1])
    return float(np.nanmin(d)) if np.isfinite(d).any() else None


def _near_player_box(
    players: pd.DataFrame | None, frame: int, xy: tuple[float, float], margin: float
) -> bool:
    """Ball pixel inside some player's bbox grown by `margin` x its height (a contact)."""
    if players is None or players.empty or "x1" not in players.columns:
        return False
    rows = players[players["frame"] == frame]
    for x1, y1, x2, y2 in rows[["x1", "y1", "x2", "y2"]].to_numpy(np.float64):
        m = margin * (y2 - y1)
        if x1 - m <= xy[0] <= x2 + m and y1 - m <= xy[1] <= y2 + m:
            return True
    return False


def detect_bounces(
    ball: pd.DataFrame,
    mapper: CourtMapper,
    players: pd.DataFrame | None,
    p: BounceParams,
) -> list[Bounce]:
    """`ball`: frame, visible, x_px, y_px (one row per frame, frame == row index).
    `players`: frame, cx, cy (court metres of each player's feet), or None."""
    vis = ball["visible"].to_numpy(bool)
    y = ball["y_px"].to_numpy(np.float64)
    x = ball["x_px"].to_numpy(np.float64)
    frames = ball["frame"].to_numpy(np.int64)
    k, dt = p.k, p.k / p.fps
    at_ball = mapper.at_height(p.radius_m)
    ground = at_ball.to_court(frames, np.column_stack([x, y]))
    scale = at_ball.px_per_metre(frames, ground)
    cands: list[tuple[int, float]] = []
    for i in range(k, len(y) - k):
        if not vis[i - k : i + k + 1].all():
            continue
        seg = y[i - k : i + k + 1]
        if y[i] < seg.max():  # not the lowest point (largest image y) of the window
            continue
        if not np.isfinite(scale[i]) or scale[i] <= 0:
            continue
        before = (y[i] - y[i - k]) / dt / scale[i]
        after = (y[i + k] - y[i]) / dt / scale[i]
        if before >= p.min_down_speed_mps and after <= p.max_after_ratio * before:
            cands.append((i, before))
    # Non-maximum suppression: one landing per `nms_s`, the one with the hardest landing.
    win = max(1, round(p.nms_s * p.fps))
    kept: list[tuple[int, float]] = []
    for i, v in sorted(cands, key=lambda c: -c[1]):
        if all(abs(i - j) > win for j, _ in kept):
            kept.append((i, v))
    out: list[Bounce] = []
    for i, v in sorted(kept):
        f = int(frames[i])
        cx, cy = float(ground[i, 0]), float(ground[i, 1])
        if not inside_court(np.array([[cx, cy]]), p.size_m, p.max_out_m)[0]:
            continue  # implausible landing: the ball turned in the air (a contact)
        if _near_player_box(players, f, (float(x[i]), float(y[i])), p.bbox_margin):
            continue
        dist = _nearest_player_dist(players, f, (cx, cy), p.fps)
        if dist is not None and dist < p.min_player_dist_m:
            continue
        out.append(Bounce(f, (cx, cy), v, dist))
    return out


def apply_bounces(ball: pd.DataFrame, bounces: list[Bounce]) -> pd.DataFrame:
    """Set is_bounce / court_x / court_y on the ball table (spec: only on bounces)."""
    df = ball.copy()
    is_bounce = np.zeros(len(df), dtype=bool)
    cx = np.full(len(df), np.nan)
    cy = np.full(len(df), np.nan)
    pos = {int(f): i for i, f in enumerate(df["frame"].to_numpy(np.int64))}
    for b in bounces:
        i = pos[b.frame]
        is_bounce[i] = True
        cx[i], cy[i] = b.court_xy
    df["is_bounce"], df["court_x"], df["court_y"] = is_bounce, cx, cy
    return df
