"""Touches: verification, NMS, attribution, body part, type and rally outcome.

Spec "Algorithm details: events" after kinematic candidates (`events.candidates`):

1. Keypoint condition: the ball is within `max_dist_bbox_ratio` bbox heights of some
   player's keypoint (normalised by depth through the bbox height).
2. NMS: one candidate per `nms_window` frames, the strongest.
3. Attribution, local step: s_p = sum_{t in W} c_{p,t} / (d_{p,t} + eps) over +-W frames,
   d = ball-to-nearest-keypoint distance (in bbox heights, ADR-0025), c = that keypoint's
   confidence; normalised to probabilities.
4. Attribution, global step: Viterbi over the rally with the rules: the serve comes from the
   serving team; after a net crossing the next touch is the other team; <= 3 touches per side;
   two consecutive touches on a side by different players. A rule-breaking sequence (double
   touch, 4 touches) is kept only when its posterior is >= `violation_min_prob`; it is then a
   fault that closes the rally.
5. Body part: the keypoint group nearest the ball at contact; two groups within
   `body_part_margin` of each other -> low confidence.
6. Type: serve (first touch), reception (first on a side after a serve), defense (first on a
   side after an attack), set (second on a side, not crossing), attack (crosses the net);
   shark attack = attack with an ankle above the head, <= `shark_max_net_dist_m` from the net.
7. Outcome: ball_in -> point to the hitter (if it landed on the other side), ball_out / net ->
   point to the opponent; a landing within `line_uncertain_m` of a line is uncertain.

Net crossing: a touch "crosses" when the next contact (or the landing) is on the other side
of the net. Sides are known from the players' feet in court metres (ADR-0025).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from footvision.players.pose import (
    HEAD,
    L_ANKLE,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    R_ANKLE,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
)
from footvision.schemas import BodyPart, TouchType

FloatArray = NDArray[np.float64]
SLOTS = ("A1", "A2", "B1", "B2")
PoseIndex = Mapping[tuple[int, str], FloatArray]  # (frame, player_id) -> (17, 3)


@dataclass(frozen=True)
class TouchParams:
    fps: float
    size_m: float
    max_dist_bbox_ratio: float
    nms_window: int
    attribution_window: int
    eps: float
    keypoint_min_conf: float
    body_part_margin: float
    body_part_frames: int
    foot_extension: float
    shark_max_net_dist_m: float
    max_touches_per_side: int
    no_consecutive_touch: bool
    violation_min_prob: float
    line_uncertain_m: float


@dataclass
class TouchEvent:
    frame: int
    kind: str
    score: float
    ball_xy: tuple[float, float]
    probs: dict[str, float] = field(default_factory=dict)
    player: str | None = None
    side: str | None = None
    body_part: BodyPart = BodyPart.FOOT
    body_part_low_confidence: bool = False
    type: TouchType = TouchType.SET
    shark: bool = False
    crosses_net: bool = False
    court_xy: tuple[float, float] | None = None
    ball_landing_xy: tuple[float, float] | None = None
    landing_source: str | None = None


# ----------------------------------------------------------------------------- lookup helpers
class Scene:
    """Per-frame access to players and poses."""

    def __init__(self, players: pd.DataFrame, pose: PoseIndex, size_m: float) -> None:
        self.size_m = size_m
        self.pose = pose
        self._by_frame: dict[int, pd.DataFrame] = {
            int(g["frame"].iloc[0]): g for _, g in players.groupby("frame")
        }

    def players_at(self, frame: int) -> pd.DataFrame | None:
        return self._by_frame.get(frame)

    def player_row(self, frame: int, pid: str, search: int = 0) -> pd.Series | None:
        for df in range(search + 1):
            for f in (frame - df, frame + df) if df else (frame,):
                rows = self._by_frame.get(f)
                if rows is not None:
                    hit = rows[rows["player_id"] == pid]
                    if not hit.empty:
                        return hit.iloc[0]
        return None

    def keypoints(self, frame: int, pid: str, search: int = 0) -> tuple[int, FloatArray] | None:
        for df in range(search + 1):
            for f in (frame - df, frame + df) if df else (frame,):
                kp = self.pose.get((f, pid))
                if kp is not None:
                    return f, kp
        return None

    def side(self, frame: int, pid: str) -> str | None:
        row = self.player_row(frame, pid, search=30)
        if row is None:
            return None
        return "near" if float(row["cy"]) < self.size_m else "far"


def nearest_keypoint(
    kps: FloatArray, xy: tuple[float, float], min_conf: float
) -> tuple[float, float]:
    """(distance px, confidence) of the keypoint nearest `xy` among confident ones."""
    ok = kps[:, 2] >= min_conf
    if not ok.any():
        return math.inf, 0.0
    d = np.hypot(kps[ok, 0] - xy[0], kps[ok, 1] - xy[1])
    i = int(np.argmin(d))
    return float(d[i]), float(kps[ok][i, 2])


def _bbox_h(row: pd.Series) -> float:
    return max(1.0, float(row["y2"]) - float(row["y1"]))


def _bbox_dist(row: pd.Series, xy: tuple[float, float]) -> float:
    dx = max(float(row["x1"]) - xy[0], 0.0, xy[0] - float(row["x2"]))
    dy = max(float(row["y1"]) - xy[1], 0.0, xy[1] - float(row["y2"]))
    return math.hypot(dx, dy)


# ----------------------------------------------------------------------------- 1-2. verify + NMS
def verify(cands: Sequence[Mapping[str, Any]], scene: Scene, p: TouchParams) -> list[TouchEvent]:
    """Keep kinematic candidates that are close to a keypoint (spec condition 2).

    Occluded candidates (ball hidden at contact) pass when the gap midpoint lies inside a
    player's bbox. Players with no pose at the frame fall back to the bbox (ball inside it).
    """
    out: list[TouchEvent] = []
    for c in cands:
        f = int(c["frame"])
        xy = (float(c["ball_x"]), float(c["ball_y"]))
        rows = scene.players_at(f)
        if rows is None:
            continue
        best = math.inf
        for _, r in rows.iterrows():
            pid = str(r["player_id"])
            if c["kind"] == "occluded":
                ratio = _bbox_dist(r, xy) / _bbox_h(r)
            else:
                kp = scene.keypoints(f, pid, search=1)
                if kp is None:
                    ratio = math.inf if _bbox_dist(r, xy) > 0 else 0.0
                else:
                    d, _ = nearest_keypoint(kp[1], xy, p.keypoint_min_conf)
                    ratio = d / _bbox_h(r)
            best = min(best, ratio)
        if best < p.max_dist_bbox_ratio or (c["kind"] == "occluded" and best == 0.0):
            out.append(TouchEvent(f, str(c["kind"]), float(c["score"]), xy))
    return out


def nms(events: list[TouchEvent], window: int) -> list[TouchEvent]:
    kept: list[TouchEvent] = []
    for e in sorted(events, key=lambda e: -e.score):
        if all(abs(e.frame - k.frame) > window for k in kept):
            kept.append(e)
    return sorted(kept, key=lambda e: e.frame)


# ----------------------------------------------------------------------------- 3. local scores
def local_probs(
    e: TouchEvent, ball: pd.DataFrame, scene: Scene, p: TouchParams
) -> dict[str, float]:
    """s_p = sum c / (d + eps) over +-W frames, normalised over the players present."""
    w = p.attribution_window
    scores = dict.fromkeys(SLOTS, 0.0)
    lo, hi = max(0, e.frame - w), min(len(ball) - 1, e.frame + w)
    vis = ball["visible"].to_numpy(bool)
    xs = ball["x_px"].to_numpy(np.float64)
    ys = ball["y_px"].to_numpy(np.float64)
    used_pose = False
    for t in range(lo, hi + 1):
        if not vis[t]:
            continue
        rows = scene.players_at(t)
        if rows is None:
            continue
        for _, r in rows.iterrows():
            pid = str(r["player_id"])
            kp = scene.pose.get((t, pid))
            if kp is None:
                continue
            d, c = nearest_keypoint(kp, (xs[t], ys[t]), p.keypoint_min_conf)
            if math.isfinite(d):
                scores[pid] += c / (d / _bbox_h(r) + p.eps)
                used_pose = True
    if not used_pose:  # no pose in the window: bbox distance, confidence 0.5
        rows = scene.players_at(e.frame)
        if rows is not None:
            for _, r in rows.iterrows():
                d = _bbox_dist(r, e.ball_xy) / _bbox_h(r)
                scores[str(r["player_id"])] += 0.5 / (d + p.eps)
    total = sum(scores.values())
    if total <= 0:
        return dict.fromkeys(SLOTS, 0.25)
    floor = 1e-4
    probs = {s: max(v / total, floor) for s, v in scores.items()}
    z = sum(probs.values())
    return {s: v / z for s, v in probs.items()}


# ----------------------------------------------------------------------------- 4. Viterbi
@dataclass(frozen=True)
class Decoded:
    players: list[str]
    log_prob: float
    violation: str | None = None  # first rule broken (free decoding only)
    violation_index: int | None = None


def _team(pid: str) -> str:
    return pid[0]


def check_rules(
    seq: Sequence[str],
    sides: Sequence[Mapping[str, str | None]],
    serving_team: str | None,
    max_per_side: int,
    no_consecutive: bool,
) -> tuple[str | None, int | None]:
    """First rule violation in an attribution sequence: (kind, touch index)."""
    count = 0
    for i, pid in enumerate(seq):
        if i == 0:
            if serving_team is not None and _team(pid) != serving_team:
                return "wrong_server", 0
            count = 1
            continue
        same_side = sides[i].get(pid) == sides[i - 1].get(seq[i - 1])
        if i == 1 and same_side:
            return "serve_not_over", 1
        if same_side:
            if no_consecutive and pid == seq[i - 1]:
                return "double_touch", i
            count += 1
            if count > max_per_side:
                return "too_many_touches", i
        else:
            count = 1
    return None, None


def viterbi(
    probs: Sequence[Mapping[str, float]],
    sides: Sequence[Mapping[str, str | None]],
    serving_team: str | None,
    max_per_side: int,
    no_consecutive: bool,
) -> Decoded | None:
    """Most likely legal attribution. State = (player, touches so far on this side)."""
    n = len(probs)
    if n == 0:
        return Decoded([], 0.0)
    # best[(pid, count)] = (log prob, path)
    best: dict[tuple[str, int], tuple[float, list[str]]] = {}
    for pid in SLOTS:
        if serving_team is not None and _team(pid) != serving_team:
            continue
        best[(pid, 1)] = (math.log(probs[0][pid]), [pid])
    for i in range(1, n):
        nxt: dict[tuple[str, int], tuple[float, list[str]]] = {}
        for (prev, count), (lp, path) in best.items():
            for pid in SLOTS:
                same_side = sides[i].get(pid) == sides[i - 1].get(prev)
                if same_side and sides[i].get(pid) is None:
                    same_side = _team(pid) == _team(prev)
                if i == 1 and same_side:
                    continue  # the serve must cross the net
                if same_side:
                    if no_consecutive and pid == prev:
                        continue
                    c = count + 1
                    if c > max_per_side:
                        continue
                else:
                    c = 1
                cand = lp + math.log(probs[i][pid])
                key = (pid, c)
                if key not in nxt or cand > nxt[key][0]:
                    nxt[key] = (cand, [*path, pid])
        best = nxt
        if not best:
            return None
    lp, path = max(best.values(), key=lambda v: v[0])
    return Decoded(path, lp)


def decode_rally(
    probs: Sequence[Mapping[str, float]],
    sides: Sequence[Mapping[str, str | None]],
    serving_team: str | None,
    p: TouchParams,
) -> Decoded:
    """Legal Viterbi path, unless the unconstrained path breaks a rule with posterior
    >= violation_min_prob (then it is kept, with the violation marked)."""
    free = [max(SLOTS, key=lambda s: pr[s]) for pr in probs]
    free_lp = sum(math.log(pr[s]) for pr, s in zip(probs, free, strict=True))
    kind, idx = check_rules(
        free, sides, serving_team, p.max_touches_per_side, p.no_consecutive_touch
    )
    legal = viterbi(probs, sides, serving_team, p.max_touches_per_side, p.no_consecutive_touch)
    if kind is None:
        return Decoded(free, free_lp)
    if legal is None:
        return Decoded(free, free_lp, kind, idx)
    post = 1.0 / (1.0 + math.exp(legal.log_prob - free_lp))
    if kind in ("double_touch", "too_many_touches") and post >= p.violation_min_prob:
        return Decoded(free, free_lp, kind, idx)
    return legal


# ----------------------------------------------------------------------------- 5. body part
def _seg_dist(p: FloatArray, a: FloatArray, b: FloatArray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom < 1e-9 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def body_part_distances(
    kps: FloatArray, xy: tuple[float, float], min_conf: float, foot_ext: float
) -> dict[BodyPart, float]:
    """Distance (px) from the ball to each keypoint group of the spec's table."""
    ball = np.asarray(xy, dtype=np.float64)
    ok = kps[:, 2] >= min_conf
    pt = kps[:, :2]
    out: dict[BodyPart, float] = {}
    head = [i for i in HEAD if ok[i]]
    if head:
        out[BodyPart.HEAD] = float(np.linalg.norm(pt[head].mean(axis=0) - ball))
    sh = [i for i in (L_SHOULDER, R_SHOULDER) if ok[i]]
    if sh:
        out[BodyPart.SHOULDER] = float(min(np.linalg.norm(pt[i] - ball) for i in sh))
    if ok[[L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]].all():
        chest = 0.7 * pt[[L_SHOULDER, R_SHOULDER]].mean(axis=0) + 0.3 * pt[[L_HIP, R_HIP]].mean(
            axis=0
        )
        out[BodyPart.CHEST] = float(np.linalg.norm(chest - ball))
    thighs = [
        (pt[h] + pt[k]) / 2.0 for h, k in ((L_HIP, L_KNEE), (R_HIP, R_KNEE)) if ok[h] and ok[k]
    ]
    if thighs:
        out[BodyPart.THIGH] = float(min(np.linalg.norm(t - ball) for t in thighs))
    feet = []
    for k, a in ((L_KNEE, L_ANKLE), (R_KNEE, R_ANKLE)):
        if ok[a]:
            tip = pt[a] + foot_ext * (pt[a] - pt[k]) if ok[k] else pt[a]
            feet.append(_seg_dist(ball, pt[a], tip))
    if feet:
        out[BodyPart.FOOT] = min(feet)
    return out


def classify_body_part(
    kps: FloatArray, xy: tuple[float, float], p: TouchParams
) -> tuple[BodyPart, bool]:
    d = body_part_distances(kps, xy, p.keypoint_min_conf, p.foot_extension)
    if not d:
        return BodyPart.FOOT, True
    ranked = sorted(d.items(), key=lambda kv: kv[1])
    low = len(ranked) > 1 and ranked[1][1] - ranked[0][1] < p.body_part_margin * max(
        ranked[0][1], 1.0
    )
    return ranked[0][0], low


def is_shark(kps: FloatArray, min_conf: float) -> bool:
    """An ankle above the head in the image (y grows downwards)."""
    head = [i for i in HEAD if kps[i, 2] >= min_conf]
    ankles = [i for i in (L_ANKLE, R_ANKLE) if kps[i, 2] >= min_conf]
    if not head or not ankles:
        return False
    return float(kps[ankles, 1].min()) < float(kps[head, 1].min())


# ----------------------------------------------------------------------------- 6-7. types, outcome
def assign_types(events: list[TouchEvent], landing_side: str | None) -> None:
    """Spec touch types. `events` carry player + side; a touch crosses the net when the next
    contact (or, for the last touch, the landing) is on the other side.

    serve: first touch. attack: crosses the net (a third touch on a side that does not cross
    is a failed attack). reception: first touch on a side after the serve. defense: first
    touch on a side after an attack. set: second touch on a side.
    """
    for i, e in enumerate(events):
        nxt_side = events[i + 1].side if i + 1 < len(events) else landing_side
        e.crosses_net = nxt_side is not None and e.side is not None and nxt_side != e.side
    count = 0
    for i, e in enumerate(events):
        if i == 0:
            e.type = TouchType.SERVE
            continue
        count = 1 if e.side != events[i - 1].side else count + 1
        if e.crosses_net or count >= 3:
            e.type = TouchType.ATTACK
        elif count == 1:
            e.type = TouchType.RECEPTION if i == 1 else TouchType.DEFENSE
        else:
            e.type = TouchType.SET


@dataclass
class Outcome:
    end_frame: int
    end_reason: str
    winner_team: str | None
    fault: str | None
    uncertain: bool


def _other(team: str | None) -> str | None:
    return None if team is None else ("B" if team == "A" else "A")


def outcome(
    rally: Mapping[str, Any],
    events: list[TouchEvent],
    landing_side: str | None,
    violation: str | None,
    violation_index: int | None,
    p: TouchParams,
) -> Outcome:
    reason = str(rally["end_reason"])
    end = int(rally["end_frame"])
    line = rally.get("landing_line_dist_m")
    uncertain = line is not None and float(line) <= p.line_uncertain_m
    if violation is not None and violation_index is not None and violation_index < len(events):
        bad = events[violation_index]
        team = bad.player[0] if bad.player else None
        return Outcome(bad.frame, violation, _other(team), violation, False)
    last = events[-1] if events else None
    hitter = last.player[0] if last and last.player else None
    if reason == "ball_in":
        if last is None or landing_side is None:
            winner = rally.get("winner_team")
        else:
            winner = hitter if landing_side != last.side else _other(hitter)
    elif reason in ("ball_out", "net"):
        winner = _other(hitter) if hitter else rally.get("winner_team")
    else:
        winner = None
    return Outcome(end, reason, winner, None, uncertain)
