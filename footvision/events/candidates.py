"""Touch candidates from ball kinematics (spec "Finding touches", first condition).

For each frame t of a rally, with k = `touches.k_frames`:

    theta_t = arccos(v_{t-k} . v_{t+k} / (|v_{t-k}| |v_{t+k}|))

where v_{t-k} = (p_t - p_{t-k}) / k and v_{t+k} = (p_{t+k} - p_t) / k are displacement
velocities in pixels per frame. t is a kinematic candidate when theta > `min_turn_deg` or the
speed ratio |v_{t+k}| / |v_{t-k}| is outside `speed_ratio_range`.

Occluded touches (spec): while the ball is hidden by a body at the moment of contact, the
direction before the gap is compared with the direction after it and the candidate sits in
the middle of the gap. Gap-filled frames (`interpolated`) count as hidden, because the
parabola fill would smooth the touch away.

The second spec condition (ball within 0.25 bbox heights of a keypoint) needs pose, so it is
applied in the touches stage. Here, a generous bbox proximity test keeps only candidates that
some player could have made, which also bounds where pose has to run (ADR-0022).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

CANDIDATE_COLUMNS = [
    "frame",
    "rally_id",
    "kind",
    "theta_deg",
    "speed_ratio",
    "score",
    "ball_x",
    "ball_y",
    "near_players",
]


@dataclass(frozen=True)
class CandidateParams:
    k: int
    min_turn_deg: float
    ratio_lo: float
    ratio_hi: float
    min_speed_px_f: float  # px per frame at video resolution
    occlusion_max_gap: int
    bbox_margin: float


def turn_and_ratio(v0: FloatArray, v1: FloatArray) -> tuple[float, float]:
    n0, n1 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1))
    if n0 < 1e-9 or n1 < 1e-9:
        return (0.0 if n0 < 1e-9 and n1 < 1e-9 else 180.0), (n1 + 1e-9) / (n0 + 1e-9)
    c = float(np.clip(np.dot(v0, v1) / (n0 * n1), -1.0, 1.0))
    return math.degrees(math.acos(c)), n1 / n0


def candidate_score(theta: float, ratio: float, p: CandidateParams) -> float:
    """>= 1 for a candidate: how far past the nearest threshold it is."""
    turn = theta / p.min_turn_deg
    lr = abs(math.log(max(ratio, 1e-9)))
    bound = math.log(p.ratio_hi) if ratio >= 1 else abs(math.log(p.ratio_lo))
    return max(turn, lr / bound if bound > 0 else 0.0)


def _hidden_runs(hidden: NDArray[np.bool_]) -> list[tuple[int, int]]:
    padded = np.concatenate([[False], hidden, [False]]).astype(np.int8)
    d = np.diff(padded)
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def near_players(
    players: pd.DataFrame, frame: int, xy: tuple[float, float], margin: float
) -> list[str]:
    """Players whose bbox, grown by `margin` x its height, contains the ball at `frame`."""
    rows = players[players["frame"] == frame]
    out: list[str] = []
    for _, r in rows.iterrows():
        h = float(r["y2"] - r["y1"])
        m = margin * h
        if r["x1"] - m <= xy[0] <= r["x2"] + m and r["y1"] - m <= xy[1] <= r["y2"] + m:
            out.append(str(r["player_id"]))
    return out


def rally_candidates(
    ball: pd.DataFrame,
    players: pd.DataFrame,
    rally_id: int,
    start: int,
    end: int,
    p: CandidateParams,
) -> list[dict[str, object]]:
    """Candidates within frames [start, end] of one rally.

    `ball`: one row per frame (frame == index): visible, interpolated, x_px, y_px.
    `players`: frame, player_id, x1, y1, x2, y2.
    """
    k = p.k
    lo = max(0, start - k)
    hi = min(len(ball) - 1, end)
    seg = ball.iloc[lo : hi + 1]
    seen = seg["visible"].to_numpy(bool) & ~seg["interpolated"].to_numpy(bool)
    vis = seg["visible"].to_numpy(bool)
    pts = seg[["x_px", "y_px"]].to_numpy(np.float64)
    out: list[dict[str, object]] = []

    def add(frame: int, kind: str, theta: float, ratio: float, xy: tuple[float, float]) -> None:
        near = near_players(players, frame, xy, p.bbox_margin)
        if not near:
            return
        out.append(
            {
                "frame": frame,
                "rally_id": rally_id,
                "kind": kind,
                "theta_deg": theta,
                "speed_ratio": ratio,
                "score": candidate_score(theta, ratio, p),
                "ball_x": xy[0],
                "ball_y": xy[1],
                "near_players": near,
            }
        )

    for i in range(k, len(seg) - k):
        f = lo + i
        if f < start or not vis[i - k : i + k + 1].all() or not seen[i]:
            continue
        v0 = (pts[i] - pts[i - k]) / k
        v1 = (pts[i + k] - pts[i]) / k
        if max(np.linalg.norm(v0), np.linalg.norm(v1)) < p.min_speed_px_f:
            continue
        theta, ratio = turn_and_ratio(v0, v1)
        if theta > p.min_turn_deg or not p.ratio_lo <= ratio <= p.ratio_hi:
            add(
                f,
                "turn" if theta > p.min_turn_deg else "speed",
                theta,
                ratio,
                (pts[i, 0], pts[i, 1]),
            )

    # Occluded contacts: a short hidden run with a direction/speed change across it.
    for a, b in _hidden_runs(~seen):
        if a < 2 or b > len(seg) - 2 or b - a > p.occlusion_max_gap:
            continue
        if not (seen[a - 2 : a].all() and seen[b : b + 2].all()):
            continue
        v0 = pts[a - 1] - pts[a - 2]
        v1 = pts[b + 1] - pts[b]
        if max(np.linalg.norm(v0), np.linalg.norm(v1)) < p.min_speed_px_f:
            continue
        theta, ratio = turn_and_ratio(v0, v1)
        if theta > p.min_turn_deg or not p.ratio_lo <= ratio <= p.ratio_hi:
            mid = lo + (a + b - 1) // 2
            xy = (pts[a - 1] + pts[b]) / 2.0
            if mid >= start:
                add(mid, "occluded", theta, ratio, (float(xy[0]), float(xy[1])))
    return sorted(out, key=lambda c: int(c["frame"]))  # type: ignore[call-overload]


def clusters(frames: list[int], gap: int) -> list[tuple[int, int]]:
    """Group sorted candidate frames into [first, last] clusters (frames <= gap apart)."""
    out: list[tuple[int, int]] = []
    for f in sorted(frames):
        if out and f - out[-1][1] <= gap:
            out[-1] = (out[-1][0], f)
        else:
            out.append((f, f))
    return out
