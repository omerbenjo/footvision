"""Spec rally state machine (4 states):

    IDLE --ball still near a baseline for serve_still_s--> SERVE_READY
    SERVE_READY --speed spike (the serve kick)--> IN_PLAY
    SERVE_READY --no kick for serve_timeout_s--> IDLE
    IN_PLAY --bounce / ball stopped at the net / ball lost dead_after_lost_s--> DEAD
    DEAD --after dead_hold_s--> IDLE

In footvolley the ball rests on the sand before every serve, so SERVE_READY is the most
reliable rally start. A ball that comes to rest during play without a detected bounce
(it rolled, or the bounce was missed) ends the rally where it stopped.

End reasons: `ball_in` / `ball_out` (bounce inside / outside the court lines), `net` (ball
stopped within `net_stop_dist_m` of the net), `lost` (not seen for `dead_after_lost_s`).
`too_many_touches` and `double_touch` are set later by the touches stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from footvision.court import CourtMapper, distance_to_lines, inside_court
from footvision.schemas import RallyState


class EndReason(StrEnum):
    BALL_IN = "ball_in"
    BALL_OUT = "ball_out"
    NET = "net"
    LOST = "lost"
    TOO_MANY_TOUCHES = "too_many_touches"
    DOUBLE_TOUCH = "double_touch"


@dataclass(frozen=True)
class RallyParams:
    fps: float
    size_m: float
    serve_still_s: float
    serve_timeout_s: float
    dead_after_lost_s: float
    dead_hold_s: float
    still_max_speed_mps: float
    serve_kick_min_speed_mps: float
    serve_zone_m: float
    net_stop_dist_m: float
    fallback_min_flight_s: float
    radius_m: float = 0.0  # ball centre height when resting on the sand


@dataclass
class RallyResult:
    rally_id: int
    start_frame: int
    end_frame: int
    serve_ready_frame: int | None
    serve_xy: tuple[float, float] | None  # where the ball rested before the serve
    serving_side: str | None  # near / far
    end_reason: str
    landing_xy: tuple[float, float] | None = None
    landing_line_dist_m: float | None = None
    start_kind: str = "serve"  # serve | flight (fallback)
    serving_team: str | None = None
    winner_team: str | None = None

    def to_json(self) -> dict[str, Any]:
        def r(xy: tuple[float, float] | None) -> list[float] | None:
            return None if xy is None else [round(xy[0], 3), round(xy[1], 3)]

        return {
            "rally_id": self.rally_id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "serve_ready_frame": self.serve_ready_frame,
            "serve_xy": r(self.serve_xy),
            "serving_side": self.serving_side,
            "serving_team": self.serving_team,
            "end_reason": self.end_reason,
            "landing_xy": r(self.landing_xy),
            "landing_line_dist_m": (
                None if self.landing_line_dist_m is None else round(self.landing_line_dist_m, 3)
            ),
            "winner_team": self.winner_team,
            "start_kind": self.start_kind,
        }


@dataclass
class FsmOutput:
    rallies: list[RallyResult]
    states: list[str]  # per frame
    transitions: list[dict[str, Any]] = field(default_factory=list)


def _side(y: float, size_m: float) -> str:
    return "near" if y < size_m else "far"


def _in_serve_zone(xy: tuple[float, float], size_m: float, zone: float) -> bool:
    x, y = xy
    if not -zone <= x <= size_m + zone:
        return False
    return abs(y) <= zone or abs(y - 2 * size_m) <= zone


def segment(ball: pd.DataFrame, mapper: CourtMapper, p: RallyParams) -> FsmOutput:
    """Run the FSM over `ball` (frame, visible, x_px, y_px, vx, vy, is_bounce, court_x,
    court_y; one row per frame)."""
    n = len(ball)
    frames = ball["frame"].to_numpy(np.int64)
    vis = ball["visible"].to_numpy(bool)
    x = ball["x_px"].to_numpy(np.float64)
    y = ball["y_px"].to_numpy(np.float64)
    speed_px = np.hypot(ball["vx"].to_numpy(np.float64), ball["vy"].to_numpy(np.float64))
    bounce = ball["is_bounce"].to_numpy(bool)
    bx = ball["court_x"].to_numpy(np.float64)
    by = ball["court_y"].to_numpy(np.float64)
    at_ball = mapper.at_height(p.radius_m)
    ground = at_ball.to_court(frames, np.column_stack([x, y]))
    # Image speed over the local pixel scale: ~m/s while the ball is near the sand (resting,
    # being kicked), which is where the thresholds apply. In the air the ground point is
    # meaningless but the ball is neither still nor resting, so only "moving" matters.
    scale = np.clip(np.nan_to_num(at_ball.px_per_metre(frames, ground), nan=1.0), 1.0, None)
    speed = speed_px / scale
    still_thr = p.still_max_speed_mps
    kick_thr = p.serve_kick_min_speed_mps
    still_need = max(1, round(p.serve_still_s * p.fps))
    timeout = round(p.serve_timeout_s * p.fps)
    lost_need = max(1, round(p.dead_after_lost_s * p.fps))
    hold = round(p.dead_hold_s * p.fps)
    flight_need = round(p.fallback_min_flight_s * p.fps)

    state = RallyState.IDLE
    states: list[str] = []
    transitions: list[dict[str, Any]] = []
    rallies: list[RallyResult] = []
    still_run = 0  # consecutive visible still frames
    moving_run = 0  # consecutive visible frames neither still nor a kick (SERVE_READY)
    flight_run = 0  # consecutive visible, not resting frames (fallback start)
    lost_run = 0
    last_visible = -1
    entered = 0  # frame index the current state was entered
    ready_frame: int | None = None
    ready_xy: tuple[float, float] | None = None
    start = 0
    start_kind = "serve"

    def go(new: RallyState, i: int, why: str) -> None:
        nonlocal state, entered
        transitions.append(
            {"frame": int(frames[i]), "from": state.value, "to": new.value, "why": why}
        )
        state, entered = new, i

    def close(i_end: int, reason: EndReason, land: tuple[float, float] | None) -> None:
        line = None if land is None else float(distance_to_lines(np.array([land]), p.size_m)[0])
        rallies.append(
            RallyResult(
                rally_id=len(rallies) + 1,
                start_frame=int(frames[start]),
                end_frame=int(frames[i_end]),
                serve_ready_frame=None if ready_frame is None else int(frames[ready_frame]),
                serve_xy=ready_xy,
                serving_side=None if ready_xy is None else _side(ready_xy[1], p.size_m),
                end_reason=reason.value,
                landing_xy=land,
                landing_line_dist_m=line,
                start_kind=start_kind,
            )
        )

    for i in range(n):
        v = bool(vis[i])
        is_still = v and speed[i] <= still_thr
        if v:
            last_visible = i
            lost_run = 0
        else:
            lost_run += 1
        still_run = still_run + 1 if is_still else 0

        if state == RallyState.IDLE:
            # Visible and not resting (a short still blip at a lob's apex does not count).
            flight_run = flight_run + 1 if (v and still_run < still_need) else 0
            g = (float(ground[i, 0]), float(ground[i, 1]))
            if (
                still_run >= still_need
                and np.isfinite(g).all()
                and _in_serve_zone(g, p.size_m, p.serve_zone_m)
            ):
                ready_frame, ready_xy, moving_run = i, g, 0
                go(RallyState.SERVE_READY, i, "ball still near a baseline")
            elif flight_need and flight_run >= flight_need:
                ready_frame, ready_xy, start_kind = None, None, "flight"
                start = i - flight_run + 1
                go(RallyState.IN_PLAY, i, "sustained flight without a serve (fallback)")
        elif state == RallyState.SERVE_READY:
            if v and speed[i] >= kick_thr:
                start, start_kind = max(i - 1, 0), "serve"
                go(RallyState.IN_PLAY, i, "serve kick")
            elif i - entered > timeout:
                go(RallyState.IDLE, i, "no kick within serve_timeout_s")
            else:
                moving_run = moving_run + 1 if (v and not is_still) else 0
                if is_still and np.isfinite(ground[i]).all():
                    ready_xy = (float(ground[i, 0]), float(ground[i, 1]))
                if moving_run >= still_need:
                    go(RallyState.IDLE, i, "ball moved without a kick (picked up)")
        elif state == RallyState.IN_PLAY:
            if bounce[i] and np.isfinite(bx[i]):
                land = (float(bx[i]), float(by[i]))
                inside = bool(inside_court(np.array([land]), p.size_m)[0])
                close(i, EndReason.BALL_IN if inside else EndReason.BALL_OUT, land)
                go(RallyState.DEAD, i, "bounce")
            elif lost_run >= lost_need:
                close(max(last_visible, start), EndReason.LOST, None)
                go(RallyState.DEAD, i, "ball lost")
            elif still_run >= still_need and i - still_need + 1 > start:
                j = i - still_need + 1  # where it came to rest
                g = (float(ground[j, 0]), float(ground[j, 1]))
                if np.isfinite(g).all() and abs(g[1] - p.size_m) <= p.net_stop_dist_m:
                    close(j, EndReason.NET, g)
                    go(RallyState.DEAD, i, "ball stopped at the net")
                elif np.isfinite(g).all():
                    inside = bool(inside_court(np.array([g]), p.size_m)[0])
                    close(j, EndReason.BALL_IN if inside else EndReason.BALL_OUT, g)
                    go(RallyState.DEAD, i, "ball came to rest (bounce not seen)")
        elif state == RallyState.DEAD and i - entered >= hold:
            still_run = flight_run = 0
            go(RallyState.IDLE, i, "dead_hold_s elapsed")
        states.append(state.value)

    if state == RallyState.IN_PLAY:
        close(max(last_visible, start), EndReason.LOST, None)
    return FsmOutput(rallies, states, transitions)


# ----------------------------------------------------------------------------- teams
def team_on_side(
    players: pd.DataFrame | None, frame: int, side: str, size_m: float, window: int
) -> str | None:
    """Majority team among player rows on `side` within +-window frames of `frame`."""
    if players is None or players.empty:
        return None
    rows = players[(players["frame"] >= frame - window) & (players["frame"] <= frame + window)]
    if rows.empty:
        return None
    on = rows[(rows["cy"] < size_m) == (side == "near")]
    if on.empty:
        return None
    return str(on["team"].value_counts().idxmax())


def other_team(team: str | None) -> str | None:
    return None if team is None else ("B" if team == "A" else "A")


def provisional_winner(
    r: RallyResult, players: pd.DataFrame | None, size_m: float, window: int
) -> str | None:
    """Winner from the landing alone (the touches stage refines it with the last hitter).

    ball_in on side X: the team on the other side attacked and wins. ball_out landing
    beyond side X: the team on the other side hit it out, so the team on side X wins.
    """
    if r.landing_xy is None or r.end_reason not in (EndReason.BALL_IN, EndReason.BALL_OUT):
        return None
    side = _side(r.landing_xy[1], size_m)
    team_there = team_on_side(players, r.end_frame, side, size_m, window)
    if r.end_reason == EndReason.BALL_IN:
        return other_team(team_there)
    return team_there


def compress_states(states: list[str], frames: list[int]) -> list[dict[str, Any]]:
    """Run-length encode the per-frame states: [{state, start_frame, end_frame}]."""
    out: list[dict[str, Any]] = []
    for s, f in zip(states, frames, strict=True):
        if out and out[-1]["state"] == s:
            out[-1]["end_frame"] = f
        else:
            out.append({"state": s, "start_frame": f, "end_frame": f})
    return out
