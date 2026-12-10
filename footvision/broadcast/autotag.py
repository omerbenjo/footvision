"""Automatic attack tags for one broadcast match (ADR-0039).

Inputs per point: the detections (`broadcast detect`), the frame-to-reference homographies
(`broadcast pano`) and the court marked on the panorama (`court.json`). Steps:
1. **Frames:** ball candidates cleaned (overlays, sizes, spots that stay put in the image or
   in the panorama), one ball per frame by Viterbi, players' feet and the ball's net side in
   court units (`build_frames`).
2. **Events:** crossings, senders and outcomes (`attacks.find_events`).
3. **Teams:** which team stood on which side is voted per set (`side_votes`): the first
   crossing of a rally is the serve of the previous point's winner, and an attack that lands
   untouched in the court is the point winner's. Sides change every 6 points.
4. **Tags:** attacks and free balls (not the serve) in the tag screen's format, each with the
   reasons it may be wrong (`auto_tags`). Dug or not comes from the rally: dug when the
   ball crossed back later in the rally, not dug when it was the rally's last crossing and
   the attackers won the point on the scoreboard; else the touch rule of `find_events`.
   Which of the two teammates sent it is a guess from
   the side of the court they stood on, and is always flagged.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from footvision.broadcast.attacks import (
    AttackRules,
    Cand,
    Event,
    Frame,
    PlayerObs,
    clean_candidates,
    find_events,
    track_ball,
)
from footvision.broadcast.pano import SIZE, FloatArray, apply, court_from_corners
from footvision.config import Box, BroadcastConfig

GUESS_PLAYER_HE = "איזה מבין שני השחקנים: ניחוש"
UNSURE_TEAM_HE = "איזו קבוצה: לא בטוח"
NEAR_LIMIT_HE = "מרחק מהרשת {:.1f} מ׳: קרוב לגבול"  # noqa: RUF001
NOTE_HE = ("תיוג אוטומטי ראשוני: מעבר כדור מעל הרשת, השולח לפי הקרבה לכדור, אזור לפי מקום "
           "הנגיעה/הנחיתה. לא נבדק מול תיוג ידני.")  # fmt: skip


@dataclass(frozen=True)
class Court:
    """Reference-frame pixels (960x540) to court units, and the net plane's image line."""

    h_from_ref: FloatArray
    net_ref: FloatArray  # two reference-frame points on the projected net plane
    half_m: float

    def side(self, p_ref: Sequence[float]) -> int:
        """-1 on the court's x < 0 half, +1 on the other, 0 on the line."""
        (x0, y0), (x1, y1) = self.net_ref

        def cross(q: Sequence[float]) -> float:
            return float((x1 - x0) * (q[1] - y0) - (y1 - y0) * (q[0] - x0))

        neg = apply(np.linalg.inv(self.h_from_ref), [(-0.5, 0.5)])[0]
        return int(np.sign(cross(p_ref)) * -np.sign(cross(neg)))


def court_from_canvas(
    corners_canvas: Sequence[tuple[float, float]], canvas_offset: tuple[float, float],
    half_m: float,
) -> Court:  # fmt: skip
    """Court from its corners marked on the panorama (near-left, near-right, far-right,
    far-left); canvas pixel + offset = reference pixel."""
    ref = [(x + canvas_offset[0], y + canvas_offset[1]) for x, y in corners_canvas]
    h = court_from_corners(ref)
    net = apply(np.linalg.inv(h), [(0.0, 0.0), (0.0, 1.0)])
    return Court(h, net, half_m)


def save_court(path: Path, court: Court, corners_canvas: Sequence[tuple[float, float]]) -> None:
    doc = {"H_court_from_ref": court.h_from_ref.tolist(), "net_line_ref": court.net_ref.tolist(),
           "half_m": court.half_m, "corners_canvas": [list(c) for c in corners_canvas]}  # fmt: skip
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")


def load_court(path: Path) -> Court:
    d = json.loads(path.read_text(encoding="utf-8"))
    return Court(np.array(d["H_court_from_ref"], np.float64),
                 np.array(d["net_line_ref"], np.float64), float(d["half_m"]))  # fmt: skip


def rules(cfg: BroadcastConfig) -> AttackRules:
    return AttackRules(cfg.attack_max_m, cfg.court_half_m, cfg.serve_min_x, cfg.touch_max,
                       cfg.touch_before_s, cfg.deep_from, cfg.out_tol)  # fmt: skip


def drop_static_in_pano(
    cands: list[list[Cand]], ts: Sequence[float], hs: Sequence[FloatArray | None], scale: float,
    cfg: BroadcastConfig,
) -> list[list[Cand]]:  # fmt: skip
    """Drop candidates whose panorama position comes back in other frames of the point
    (a head in the crowd stays put on the panorama while the camera pans; the ball doesn't)."""
    pos: list[tuple[int, int, float, float]] = []  # frame, candidate, panorama x, y
    for i, (cs, h) in enumerate(zip(cands, hs, strict=True)):
        if h is not None and cs:
            for j, q in enumerate(apply(h, [(c.u * scale, c.v * scale) for c in cs])):
                pos.append((i, j, float(q[0]), float(q[1])))
    if not pos:
        return cands
    arr = np.array([(p[2], p[3]) for p in pos])
    t = np.array([ts[p[0]] for p in pos])
    drop: set[tuple[int, int]] = set()
    for k, (i, j, x, y) in enumerate(pos):
        near = (np.hypot(arr[:, 0] - x, arr[:, 1] - y) <= cfg.ball_static_ref_px) & (
            np.abs(t - t[k]) > cfg.ball_static_ref_dt_s
        )
        if int(near.sum()) >= cfg.ball_static_ref_n:
            drop.add((i, j))
    return [[c for j, c in enumerate(cs) if (i, j) not in drop] for i, cs in enumerate(cands)]


def build_frames(
    det: Mapping[str, Any], hmap: Mapping[float, FloatArray], court: Court, masks: Sequence[Box],
    cfg: BroadcastConfig,
) -> list[list[Frame]]:  # fmt: skip
    """Per live stretch of a point: frames with the tracked ball, its net side, its point on
    the sand and the players' feet, in court units. `det` is a `broadcast detect` file and
    `hmap` maps a frame time (0.1 s) to its homography into the reference frame."""
    raw = det["frames"]
    scale = SIZE[0] / float(det["frame_size"][0])
    ts = [float(f["t"]) for f in raw]
    hs = [hmap.get(round(t, 1)) for t in ts]
    cands = [[Cand((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]), b[4])
              for b in f["ball"]] for f in raw]  # fmt: skip
    cands = clean_candidates(cands, masks, cfg.ball_min_conf, cfg.ball_size_px,
                             cfg.ball_static_px, cfg.ball_static_share)  # fmt: skip
    cands = drop_static_in_pano(cands, ts, hs, scale, cfg)
    rx, ry = cfg.referee_box
    out: list[list[Frame]] = []
    for a, b in det["live"]:
        idx = [i for i, t in enumerate(ts) if a - 1e-6 <= t < b + 1e-6]
        path = track_ball([cands[i] for i in idx], 1.0 / float(det["fps"]),
                          cfg.ball_max_speed_px, cfg.ball_miss_cost)  # fmt: skip
        frames: list[Frame] = []
        for i, c in zip(idx, path, strict=True):
            h = hs[i]
            if h is None:
                frames.append(Frame(ts[i], None, 0, ()))
                continue
            to_court = court.h_from_ref @ h
            players = []
            for bx in raw[i]["players"]:
                if bx[4] < cfg.player_min_conf:
                    continue
                x, y = apply(to_court, [((bx[0] + bx[2]) / 2 * scale, bx[3] * scale)])[0]
                referee = abs(x) < rx and y < ry
                y_ok = cfg.player_court_y[0] <= y <= cfg.player_court_y[1]
                if abs(x) <= cfg.player_court_x and y_ok and not referee:
                    box = (float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3]))
                    players.append(PlayerObs(box, (float(x), float(y)), float(bx[4])))
            ball = ground = None
            side = 0
            if c is not None:
                ball = (c.u, c.v)
                side = court.side(apply(h, [(c.u * scale, c.v * scale)])[0])
                g = apply(to_court, [(c.u * scale, (c.v + c.size / 2) * scale)])[0]
                ground = (float(g[0]), float(g[1]))
            frames.append(Frame(ts[i], ball, side, tuple(players), ground))
        out.append(frames)
    return out


def point_events(stretches: Sequence[Sequence[Frame]], r: AttackRules) -> list[Event]:
    return [e for frames in stretches for e in find_events(frames, r, first_in_point=True)]


def _key(p: Mapping[str, Any]) -> str:
    return f"{p['set_no']}-{p['number']}"


def side_flipped(before: Sequence[int]) -> bool:
    """Teams change sides every 6 points played in the set."""
    return (int(before[0]) + int(before[1])) // 6 % 2 == 1


def _rally(p: Mapping[str, Any], evs: Sequence[Event]) -> list[Event]:
    return [e for e in evs if p["rally_start_s"] <= e.t_cross <= p["rally_end_s"]]


def side_votes(
    points: Sequence[Mapping[str, Any]], events: Mapping[str, Sequence[Event]]
) -> dict[int, Counter[int]]:
    """Per set: votes for team 0's side (-1 / +1) at the set's start."""
    votes: dict[int, Counter[int]] = {}
    prev_winner: int | None = None
    prev_set = None
    for p in points:
        if p["set_no"] != prev_set:
            prev_winner = None
        c = votes.setdefault(int(p["set_no"]), Counter())
        sign = -1 if side_flipped(p["before"]) else 1
        evs = events.get(_key(p), [])
        known = [e for e in evs if e.kind != "unknown"]
        rally = _rally(p, evs)
        serve = next((e for e in known if e.kind == "serve"), None) or (rally[0] if rally else None)
        if serve is not None and prev_winner is not None:
            c[(serve.from_side if prev_winner == 0 else -serve.from_side) * sign] += 1
        last = known[-1] if known else None
        winner = p.get("winner")
        if (last is not None and last.kind in ("attack", "free") and last.outcome == "zone"
                and not last.defended and winner is not None):  # fmt: skip
            c[(last.from_side if winner == 0 else -last.from_side) * sign] += 1
        prev_winner, prev_set = winner, p["set_no"]
    return votes


def auto_tags(
    points: Sequence[Mapping[str, Any]], events: Mapping[str, Sequence[Event]],
    players: Sequence[Mapping[str, Any]], cfg: BroadcastConfig,
) -> tuple[dict[str, Any], Counter[str]]:  # fmt: skip
    """The tag screen's document (players + attacks per point, each with `t` and `unsure`)
    and counts of what was kept and why the rest was not."""
    votes = side_votes(points, events)
    stats: Counter[str] = Counter()
    out: dict[str, Any] = {}
    for p in points:
        key = _key(p)
        if key not in events:
            continue
        v = votes.get(int(p["set_no"]), Counter())
        s0 = v.most_common(1)[0][0] if v else None
        sure_team = (s0 is not None and v[s0] >= cfg.side_vote_ratio * v[-s0]
                     and v[s0] >= cfg.side_vote_min)  # fmt: skip
        side0 = None if s0 is None else s0 * (-1 if side_flipped(p["before"]) else 1)
        rally = _rally(p, events[key])
        first = rally[0] if rally else None
        last = rally[-1] if rally else None
        attacks = []
        for e in events[key]:
            stats[e.kind] += 1
            if e is first:
                stats["first_crossing_as_serve"] += 1
                continue
            if e.kind not in ("attack", "free"):
                continue
            if side0 is None:
                stats["no_team_side"] += 1
                continue
            team = 0 if e.from_side == side0 else 1
            mates = [i for i, pl in enumerate(players) if pl.get("team") == team]
            if len(mates) < 2:
                stats["no_players"] += 1
                continue
            y = e.sender_ground[1] if e.sender_ground else 0.5
            unsure = [GUESS_PLAYER_HE]
            if not sure_team:
                unsure.append(UNSURE_TEAM_HE)
            if e.sender_ground is not None:
                dist = abs(e.sender_ground[0]) * cfg.court_half_m
                if abs(dist - cfg.attack_max_m) < cfg.attack_near_m:
                    unsure.append(NEAR_LIMIT_HE.format(dist))
            if e.kind == "free":
                outcome: dict[str, Any] = {"kind": "free"}
            elif e.outcome == "zone":
                outcome = {"kind": "zone", "zone": e.zone}
            elif e.outcome == "out":
                outcome = {"kind": "out"}
            else:
                stats["attack_no_outcome"] += 1
                continue
            # dug: the rally went on after it; not dug: it ended the point for the attackers
            defended = bool(e.defended)
            if any(e is r for r in rally) and e is not last:
                defended = True
            elif e is last and team == p.get("winner") and outcome["kind"] == "zone":
                defended = False
                stats["point_won_on_it"] += 1
            t = e.t_touch if e.t_touch is not None else e.t_cross
            player = mates[0] if y < 0.5 else mates[1]
            attacks.append({"player": player, "outcome": outcome, "defended": defended,
                            "t": round(t, 1), "unsure": unsure})  # fmt: skip
            stats["tagged"] += 1
        out[key] = {"attacks": attacks}
    doc = {"players": list(players), "points": out, "note_he": NOTE_HE,
           "team0_side_votes": {str(s): dict(c) for s, c in votes.items()}}  # fmt: skip
    return doc, stats


def events_json(events: Mapping[str, Sequence[Event]]) -> dict[str, list[dict[str, Any]]]:
    return {k: [asdict(e) for e in v] for k, v in events.items()}


def events_from_json(doc: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, list[Event]]:
    def ev(d: Mapping[str, Any]) -> Event:
        d = dict(d)
        for k in ("sender_ground", "zone_point"):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        return Event(**d)

    return {k: [ev(d) for d in v] for k, v in doc.items()}
