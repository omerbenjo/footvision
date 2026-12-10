from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from footvision.broadcast.attacks import Cand, Event
from footvision.broadcast.autotag import (
    GUESS_PLAYER_HE,
    UNSURE_TEAM_HE,
    auto_tags,
    build_frames,
    court_from_canvas,
    drop_static_in_pano,
    events_from_json,
    events_json,
    side_flipped,
    side_votes,
)
from footvision.config import BroadcastConfig

CFG = BroadcastConfig()
# reference-frame court: near-left, near-right, far-right, far-left; the net is at x = 480
CORNERS = [(100.0, 500.0), (860.0, 500.0), (700.0, 200.0), (260.0, 200.0)]
PLAYERS = [{"name": n, "team": t} for n, t in (("A", 0), ("B", 0), ("C", 1), ("D", 1))]


def court() -> Any:
    return court_from_canvas([(x + 10, y + 20) for x, y in CORNERS], (-10.0, -20.0), 9.0)


def test_court_from_canvas_net_and_sides() -> None:
    c = court()
    assert c.net_ref[:, 0] == pytest.approx([480.0, 480.0])
    assert c.side((300.0, 350.0)) == -1 and c.side((650.0, 350.0)) == 1


def test_side_flips_every_six_points() -> None:
    assert [side_flipped((a, 0)) for a in (0, 5, 6, 11, 12)] == [False, False, True, True, False]
    assert side_flipped((3, 4))


def test_static_spot_in_panorama_is_dropped() -> None:
    # camera pans 20 px per frame: the crowd head stays at panorama x = 100, the ball moves
    n = 8
    hs = [np.array([[1, 0, 20.0 * i], [0, 1, 0], [0, 0, 1]]) for i in range(n)]
    cands = [[Cand(100 - 20.0 * i, 50, 10, 0.9), Cand(300 + 30.0 * i, 80, 10, 0.9)]
             for i in range(n)]  # fmt: skip
    ts = [i * 0.2 for i in range(n)]
    kept = drop_static_in_pano(cands, ts, hs, 1.0, CFG)
    assert all(len(cs) == 1 and cs[0].v == 80 for cs in kept)


def test_build_frames_ball_side_and_players() -> None:
    def frame(i: int) -> dict[str, Any]:
        u = (300 + 40 * i) * 2  # ref px -> detection px (1920 wide)
        return {
            "t": i / 10,
            "ball": [[u - 10, 590, u + 10, 610, 0.9]],
            "players": [
                [860, 700, 940, 900, 0.9],  # feet at ref (450, 450): left half, near the net
                [1280, 500, 1340, 640, 0.3],  # too unsure
                [940, 840, 980, 999, 0.9],  # feet at ref (480, 500): the referee's spot
            ],
        }

    det = {"fps": 10, "frame_size": [1920, 1080], "live": [[0, 1]],
           "frames": [frame(i) for i in range(10)]}  # fmt: skip
    hmap = {round(i / 10, 1): np.eye(3) for i in range(10)}
    del hmap[0.9]  # an unregistered frame
    (stretch,) = build_frames(det, hmap, court(), [], CFG)
    assert len(stretch) == 10
    assert [f.side for f in stretch] == [-1, -1, -1, -1, -1, 1, 1, 1, 1, 0]
    assert stretch[9].ball is None and stretch[9].players == ()
    p = stretch[0].players
    assert len(p) == 1 and p[0].ground[0] == pytest.approx(-0.07, abs=0.03)
    assert stretch[0].ball_ground is not None


def point(n: int, before: tuple[int, int], winner: int, start: float) -> dict[str, Any]:
    return {"set_no": 1, "number": n, "before": list(before), "winner": winner,
            "rally_start_s": start, "rally_end_s": start + 10}  # fmt: skip


def ev(t: float, side: int, kind: str, **kw: Any) -> Event:
    return Event(t_cross=t, from_side=side, kind=kind, t_touch=t - 0.3, **kw)


POINTS = [point(1, (0, 0), 0, 0), point(2, (1, 0), 0, 20), point(3, (2, 0), 1, 40)]
EVENTS = {
    "1-1": [ev(1, -1, "unknown"),
            ev(3, 1, "attack", sender_ground=(0.1, 0.8), outcome="zone", zone=4)],
    "1-2": [ev(21, 1, "serve"),
            ev(23, -1, "attack", sender_ground=(-0.15, 0.2), outcome="zone", zone=2,
               defended=True),
            ev(25, 1, "free", sender_ground=(0.5, 0.3))],
    "1-3": [ev(41, 1, "unknown")],
}  # fmt: skip


def test_side_votes_from_serves_and_winning_attacks() -> None:
    # 1-1: undefended attack from +1 won by team 0; 1-2 and 1-3: served from +1 by team 0
    assert side_votes(POINTS, EVENTS) == {1: {1: 3}}


def test_auto_tags_skip_the_serve_and_flag_guesses() -> None:
    doc, stats = auto_tags(POINTS, EVENTS, PLAYERS, CFG)
    a1 = doc["points"]["1-1"]["attacks"]
    assert a1 == [{"player": 1, "outcome": {"kind": "zone", "zone": 4}, "defended": False,
                   "t": 2.7, "unsure": [GUESS_PLAYER_HE]}]  # fmt: skip
    a2 = doc["points"]["1-2"]["attacks"]
    assert [(a["player"], a["outcome"]) for a in a2] == [
        (2, {"kind": "zone", "zone": 2}),
        (0, {"kind": "free"}),
    ]
    assert a2[0]["defended"] and any("קרוב לגבול" in u for u in a2[0]["unsure"])  # 1.35 m
    assert doc["points"]["1-3"]["attacks"] == []
    assert stats["first_crossing_as_serve"] == 3 and stats["tagged"] == 3
    assert doc["team0_side_votes"] == {"1": {1: 3}}


def test_weak_side_vote_flags_the_team() -> None:
    doc, _ = auto_tags(POINTS[:1], {"1-1": EVENTS["1-1"]}, PLAYERS, CFG)
    assert UNSURE_TEAM_HE in doc["points"]["1-1"]["attacks"][0]["unsure"]


def test_events_json_round_trip() -> None:
    back = events_from_json(events_json(EVENTS))
    assert back == EVENTS


def test_dug_follows_the_rally_and_the_board() -> None:
    evs = {**EVENTS, "1-1": [ev(1, -1, "unknown"),
                   ev(3, 1, "attack", sender_ground=(0.1, 0.8), outcome="zone", zone=4),
                   ev(5, -1, "free", sender_ground=(-0.5, 0.3)),
                   ev(7, 1, "attack", sender_ground=(0.1, 0.2), outcome="zone", zone=1,
                      defended=True)]}  # fmt: skip
    doc, stats = auto_tags(POINTS, evs, PLAYERS, CFG)  # sides from the serves of 1-2 and 1-3
    attacks = doc["points"]["1-1"]["attacks"]
    # the first attack was returned (rally went on); the last one won the point for team 0
    assert [a["defended"] for a in attacks] == [True, True, False]
    assert stats["point_won_on_it"] == 1
