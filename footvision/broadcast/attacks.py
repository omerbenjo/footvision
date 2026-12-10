"""Attacks from ball and player detections on the court (automatic tagging, step 4; ADR-0039).

Per point, on each live stretch:
1. **Ball track:** one ball per frame, chosen by a Viterbi pass over the detector's candidates
   (confidence against image speed). Boxes inside overlays, and positions that come back in
   many frames (logos, objects in the crowd), are dropped first.
2. **Net side:** the camera stands at the net line, so the net plane projects close to a
   line in the image (through the projected post bases). The ball's side is its side of that
   line, so it works for a ball in the air too.
3. **Crossings:** consecutive tracked frames on opposite sides.
4. **Sender:** the player on the sending side closest to the ball in the second before the
   crossing. Their feet give the distance from the net:
   * sent from 1.5 m or less: an attack;
   * from further: a free ball;
   * from behind the baseline, on the point's first crossing: the serve (not counted).
5. **Outcome:**
   * the first receiving player the ball reaches: a dug attack, zoned where that player
     stands;
   * else the ball's last position on that side, on the sand: the landing zone, or out.

Court units are the half-court length S (`camera`). Zones follow the tag screen: 1-3 short
(line, middle, cross), 4-6 deep; deep is beyond half of the half-court. Line is the third on
the attacker's own lateral side.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from footvision.config import Box


@dataclass(frozen=True)
class Cand:
    u: float
    v: float
    size: float
    conf: float


@dataclass(frozen=True)
class PlayerObs:
    box: tuple[float, float, float, float]
    ground: tuple[float, float]  # feet on the court (x, y), court units
    conf: float


@dataclass(frozen=True)
class Frame:
    t: float
    ball: tuple[float, float] | None  # tracked ball, image pixels
    side: int  # -1 / +1 ball side of the net, 0 unknown
    players: tuple[PlayerObs, ...]
    ball_ground: tuple[float, float] | None = None  # ball on the sand under the camera ray


@dataclass
class Event:
    t_cross: float
    from_side: int
    sender: int | None = None  # index into the touch frame's players, None if unknown
    t_touch: float | None = None
    sender_ground: tuple[float, float] | None = None
    kind: str = "unknown"  # serve / attack / free / unknown
    outcome: str = "unknown"  # zone / out / unknown
    zone: int | None = None
    defended: bool = False
    zone_point: tuple[float, float] | None = None
    notes: list[str] = field(default_factory=list)


def inside(u: float, v: float, boxes: Sequence[Box], margin: float = 0.0) -> bool:
    return any(x1 - margin <= u <= x2 + margin and y1 - margin <= v <= y2 + margin
               for x1, y1, x2, y2 in boxes)  # fmt: skip


def clean_candidates(
    frames: Sequence[Sequence[Cand]],
    masks: Sequence[Box],
    min_conf: float,
    size_px: tuple[float, float],
    static_px: float,
    static_share: float,
) -> list[list[Cand]]:
    """Drop weak, wrong-sized and masked candidates, then positions seen in more than
    `static_share` of the frames (within `static_px`)."""
    kept = [[c for c in cs if c.conf >= min_conf and size_px[0] <= c.size <= size_px[1]
             and not inside(c.u, c.v, masks, c.size)] for cs in frames]  # fmt: skip
    pts = np.array([(c.u, c.v) for cs in kept for c in cs])
    if len(pts) == 0:
        return kept
    n = len(frames)
    out = []
    for cs in kept:
        keep = []
        for c in cs:
            near = np.hypot(pts[:, 0] - c.u, pts[:, 1] - c.v) <= static_px
            if near.sum() <= static_share * n:
                keep.append(c)
        out.append(keep)
    return out


def track_ball(
    frames: Sequence[Sequence[Cand]], dt: float, max_speed_px: float, miss_cost: float
) -> list[Cand | None]:
    """Viterbi over candidates plus a 'missing' state per frame. Emission: -log(conf);
    transition between candidates: squared image speed / max_speed_px^2, impossible beyond
    max_speed_px (scaled by the frames since the last seen ball)."""
    n = len(frames)
    if n == 0:
        return []
    # states per frame: candidates..., then missing (index len)
    cost: list[np.ndarray] = []
    back: list[np.ndarray] = []
    last_pos: list[list[tuple[float, float, int] | None]] = []  # ball position for missing paths
    for k, cs in enumerate(frames):
        m = len(cs)
        emit = np.array([-np.log(max(c.conf, 1e-6)) for c in cs] + [miss_cost])
        if k == 0:
            cost.append(emit)
            back.append(np.full(m + 1, -1))
            last_pos.append([(c.u, c.v, 0) for c in cs] + [None])
            continue
        prev = cost[-1]
        prev_pos = last_pos[-1]
        cur = np.full(m + 1, np.inf)
        arg = np.full(m + 1, -1)
        pos: list[tuple[float, float, int] | None] = [None] * (m + 1)
        for j in range(m + 1):
            for i, pc in enumerate(prev):
                if not np.isfinite(pc):
                    continue
                p = prev_pos[i]
                if j < m:
                    if p is None:
                        trans = 0.0
                    else:
                        gap = k - p[2]
                        d = np.hypot(cs[j].u - p[0], cs[j].v - p[1]) / (gap * dt)
                        if d > max_speed_px:
                            continue
                        trans = (d / max_speed_px) ** 2
                else:
                    trans = 0.0
                total = pc + trans + emit[j]
                if total < cur[j]:
                    cur[j], arg[j] = total, i
                    pos[j] = (cs[j].u, cs[j].v, k) if j < m else p
        cost.append(cur)
        back.append(arg)
        last_pos.append(pos)
    j = int(np.argmin(cost[-1]))
    path: list[Cand | None] = [None] * n
    for k in range(n - 1, -1, -1):
        path[k] = frames[k][j] if j < len(frames[k]) else None
        j = int(back[k][j]) if k > 0 else j
    return path


def zone_of(target: tuple[float, float], attacker_y: float, deep_from: float) -> int:
    """Zone 1-6 of a point on the receiving half (|x| = depth from the net, y across)."""
    depth, y = abs(target[0]), min(max(target[1], 0.0), 1.0)
    third = min(int(y * 3), 2)  # 0 near sideline, 2 far
    col = third if attacker_y < 0.5 else 2 - third  # 0 = line (attacker's side), 2 = cross
    return (4 if depth > deep_from else 1) + col


def on_court(p: tuple[float, float], tol: float) -> bool:
    return -1.0 - tol <= p[0] <= 1.0 + tol and -tol <= p[1] <= 1.0 + tol


def _touch_dist(ball: tuple[float, float], box: tuple[float, float, float, float]) -> float:
    """Image distance from the ball to a player box, in box heights (0 inside)."""
    x1, y1, x2, y2 = box
    dx = max(x1 - ball[0], 0.0, ball[0] - x2)
    dy = max(y1 - ball[1], 0.0, ball[1] - y2)
    return float(np.hypot(dx, dy) / max(y2 - y1, 1.0))


def landing_point(track: Sequence[Frame]) -> tuple[float, float] | None:
    """Where the ball meets the sand: its first lowest point in the image (the ball stops
    going down), else its last position."""
    pts = [f for f in track if f.ball is not None and f.ball_ground is not None]
    for k in range(1, len(pts) - 1):
        v0, v1, v2 = (pts[j].ball[1] for j in (k - 1, k, k + 1))  # type: ignore[index]
        if v1 >= v0 and v2 <= v1:
            return pts[k].ball_ground
    return pts[-1].ball_ground if pts else None


@dataclass(frozen=True)
class AttackRules:
    attack_max_m: float  # sent from at most this far from the net = attack
    half_m: float  # S in metres
    serve_min_x: float  # sender depth (court units) for a serve on the first crossing
    touch_max: float  # ball-to-box distance in box heights that counts as a touch
    before_s: float  # look for the sender this long before the crossing
    deep_from: float  # depth (court units) where the deep zones start
    out_tol: float  # court units of tolerance on the lines


def find_events(frames: Sequence[Frame], rules: AttackRules, first_in_point: bool) -> list[Event]:
    """Crossings, senders and outcomes on one live stretch."""
    events: list[Event] = []
    seen = [k for k, f in enumerate(frames) if f.ball is not None and f.side != 0]
    crossings = [(a, b) for a, b in itertools.pairwise(seen)
                 if frames[a].side != frames[b].side]  # fmt: skip
    for n, (a, b) in enumerate(crossings):
        ev = Event(t_cross=(frames[a].t + frames[b].t) / 2, from_side=frames[a].side)
        # sender: closest same-side player to the ball before the crossing
        best: tuple[float, int, int] | None = None
        for k in range(a, -1, -1):
            f = frames[k]
            if ev.t_cross - f.t > rules.before_s:
                break
            if f.ball is None:
                continue
            for i, p in enumerate(f.players):
                if np.sign(p.ground[0]) != ev.from_side:
                    continue
                d = _touch_dist(f.ball, p.box)
                if d <= rules.touch_max and (best is None or d < best[0]):
                    best = (d, k, i)
        if best is not None:
            _, k, i = best
            ev.sender, ev.t_touch = i, frames[k].t
            ev.sender_ground = frames[k].players[i].ground
            depth = abs(ev.sender_ground[0])
            if first_in_point and n == 0 and depth >= rules.serve_min_x:
                ev.kind = "serve"
            elif depth * rules.half_m <= rules.attack_max_m:
                ev.kind = "attack"
            else:
                ev.kind = "free"
        else:
            ev.notes.append("sender not seen")
        # outcome: first receiving player reached, else the last ball position on that side
        end = crossings[n + 1][0] if n + 1 < len(crossings) else len(frames) - 1
        track: list[Frame] = []
        for k in range(b, end + 1):
            f = frames[k]
            if f.ball is None or f.side != -ev.from_side:
                continue
            ball = f.ball
            touched = sorted(
                (p for p in f.players if np.sign(p.ground[0]) == -ev.from_side
                 and _touch_dist(ball, p.box) <= rules.touch_max),
                key=lambda p: _touch_dist(ball, p.box),
            )  # fmt: skip
            if touched:
                ev.defended, ev.zone_point = True, touched[0].ground
                break
            track.append(f)
        if not ev.defended:
            ev.zone_point = landing_point(track)
        if ev.zone_point is not None and ev.kind in ("attack", "free", "unknown"):
            if ev.defended or on_court(ev.zone_point, rules.out_tol):
                attacker_y = ev.sender_ground[1] if ev.sender_ground else 0.5
                ev.outcome, ev.zone = "zone", zone_of(ev.zone_point, attacker_y, rules.deep_from)
            else:
                ev.outcome = "out"
        events.append(ev)
    return events
