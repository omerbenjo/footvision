"""Touch layer on a simulated rally (serve, reception, set, attack) and its rule logic."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from footvision.config import PipelineConfig
from footvision.events.bounces import BounceParams, apply_bounces, detect_bounces
from footvision.events.candidates import CandidateParams, rally_candidates
from footvision.events.rally import RallyParams, segment
from footvision.events.touches import (
    Scene,
    TouchEvent,
    TouchParams,
    assign_types,
    check_rules,
    classify_body_part,
    decode_rally,
    is_shark,
)
from footvision.schemas import BodyPart, TouchType
from footvision.stages.touches import build_rally
from tests import synth

R = synth.BALL_R
PLAYERS = {"A1": (3.88, -0.75), "A2": (6.0, 5.0), "B1": (2.5, 13.0), "B2": (6.0, 12.0)}


def _params(cfg: PipelineConfig) -> TouchParams:
    t = cfg.touches
    return TouchParams(
        fps=synth.FPS,
        size_m=synth.S,
        max_dist_bbox_ratio=t.max_dist_bbox_ratio,
        nms_window=t.nms_window,
        attribution_window=t.attribution_window,
        eps=t.attribution_eps,
        keypoint_min_conf=t.keypoint_min_conf,
        body_part_margin=t.body_part_margin,
        body_part_frames=t.body_part_frames,
        foot_extension=t.foot_extension,
        shark_max_net_dist_m=t.shark_max_net_dist_m,
        max_touches_per_side=cfg.rules.max_touches_per_side,
        no_consecutive_touch=cfg.rules.no_consecutive_touch,
        violation_min_prob=t.violation_min_prob,
        line_uncertain_m=cfg.stats.line_uncertain_m,
    )


def _scene(n: int, kicks: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict[Any, Any]]:
    cam = synth.camera()
    rows = []
    pose: dict[tuple[int, str], np.ndarray] = {}
    for pid, (x, y) in PLAYERS.items():
        box = synth.person_box(cam, x, y)
        kp = synth.skeleton_px(cam, x, y, (kicks or {}).get(pid))
        for f in range(n):
            rows.append((f, pid, pid[0], *box, x, y))
            pose[(f, pid)] = kp
    cols = ["frame", "player_id", "team", "x1", "y1", "x2", "y2", "cx", "cy"]
    return pd.DataFrame(rows, columns=cols), pose


def _rally_points() -> tuple[np.ndarray, list[int]]:
    serve = (4.0, -0.62, R)
    b1_chest = (2.5, 12.85, 1.32)
    b2_foot = (6.12, 11.9, 0.15)
    b1_head = (2.5, 12.92, 1.78)
    land = (7.0, 2.0, R)
    legs = [
        (serve, b1_chest, 1.2),
        (b1_chest, b2_foot, 0.9),
        (b2_foot, b1_head, 1.0),
        (b1_head, land, 0.8),
    ]
    parts = [synth.rest(serve, 2.0)]
    contacts = [len(parts[0]) - 1]
    for a, b, t in legs:
        fl = synth.flight(a, b, t)[1:]
        parts.append(fl)
        contacts.append(contacts[-1] + len(fl))
    parts.append(synth.rest(land, 4.0))
    return np.vstack(parts), contacts[:-1]  # last "contact" is the landing


def _run(cfg: PipelineConfig) -> tuple[Any, list[int]]:
    pts, contacts = _rally_points()
    players, pose = _scene(len(pts))
    m = synth.mapper()
    ball = synth.ball_table(pts)
    b = cfg.ball
    bp = BounceParams(
        synth.FPS,
        b.bounce_min_down_speed_mps,
        b.bounce_max_after_ratio,
        b.bounce_k_frames,
        b.bounce_nms_s,
        b.bounce_min_player_dist_m,
        b.radius_m,
        synth.S,
        b.bounce_max_out_m,
        b.bounce_bbox_margin,
    )
    ball = apply_bounces(ball, detect_bounces(ball, m, players, bp))
    r = cfg.rally
    fsm = segment(
        ball,
        m,
        RallyParams(
            synth.FPS,
            synth.S,
            r.serve_still_s,
            r.serve_timeout_s,
            r.dead_after_lost_s,
            r.dead_hold_s,
            r.still_max_speed_mps,
            r.serve_kick_min_speed_mps,
            r.serve_zone_m,
            r.net_stop_dist_m,
            r.fallback_min_flight_s,
            b.radius_m,
        ),
    )
    (rally,) = fsm.rallies
    rally.serving_team = "A"
    t = cfg.touches
    cp = CandidateParams(
        t.k_frames,
        t.min_turn_deg,
        t.speed_ratio_range[0],
        t.speed_ratio_range[1],
        t.min_ball_speed_px_s / synth.FPS,
        t.occlusion_max_gap_frames,
        t.candidate_bbox_margin,
    )
    cands = pd.DataFrame(rally_candidates(ball, players, 1, rally.start_frame, rally.end_frame, cp))
    out = build_rally(rally.to_json(), cands, ball, Scene(players, pose, synth.S), _params(cfg))
    return out, contacts


def test_simulated_rally_end_to_end(config: PipelineConfig) -> None:
    rally, contacts = _run(config)
    got = [(t.player, t.type.value, t.body_part.value) for t in rally.touches]
    assert got == [
        ("A1", "serve", "foot"),
        ("B1", "reception", "chest"),
        ("B2", "set", "foot"),
        ("B1", "attack", "head"),
    ]
    for t, f in zip(rally.touches, contacts, strict=True):
        assert abs(t.frame - f) <= 2
    assert [t.crosses_net for t in rally.touches] == [True, False, False, True]
    assert rally.end_reason == "ball_in"
    assert rally.winner_team == "B"  # B's attack landed in on A's side
    assert rally.serving_team == "A"
    assert not rally.uncertain and rally.fault is None
    serve, attack = rally.touches[0], rally.touches[3]
    assert serve.landing_source == "receiver" and serve.ball_landing_xy == PLAYERS["B1"]
    assert attack.landing_source == "bounce"
    assert attack.ball_landing_xy is not None
    assert math.dist(attack.ball_landing_xy, (7.0, 2.0)) < 0.2
    assert all(t.confidence is not None and t.confidence > 0.5 for t in rally.touches)


# ----------------------------------------------------------------------------- rules
SIDES = {"A1": "near", "A2": "near", "B1": "far", "B2": "far"}


def _probs(*best: str, p: float = 0.7) -> list[dict[str, float]]:
    rest = (1 - p) / 3
    return [{s: (p if s == b else rest) for s in SIDES} for b in best]


def test_check_rules() -> None:
    sides = [SIDES] * 6
    assert check_rules(["A1", "B1", "B2", "A1"], sides, "A", 3, True) == (None, None)
    assert check_rules(["A1", "B1", "B1"], sides, "A", 3, True) == ("double_touch", 2)
    assert check_rules(["A1", "B1", "B2", "B1", "B2"], sides, "A", 3, True) == (
        "too_many_touches",
        4,
    )
    assert check_rules(["B1"], sides, "A", 3, True) == ("wrong_server", 0)
    assert check_rules(["A1", "A2"], sides, "A", 3, True) == ("serve_not_over", 1)


def test_viterbi_fixes_a_weak_double_touch(config: PipelineConfig) -> None:
    p = _params(config)
    probs = _probs("A1", "B1", "B1")
    probs[2] = {"A1": 0.05, "A2": 0.05, "B1": 0.5, "B2": 0.4}  # depth-ambiguous third touch
    dec = decode_rally(probs, [SIDES] * 3, "A", p)
    assert dec.players == ["A1", "B1", "B2"] and dec.violation is None


def test_strong_double_touch_is_kept_as_fault(config: PipelineConfig) -> None:
    p = _params(config)
    sure_b1 = {"A1": 0.001, "A2": 0.001, "B1": 0.997, "B2": 0.001}
    probs = [*_probs("A1"), sure_b1, sure_b1]
    dec = decode_rally(probs, [SIDES] * 3, "A", p)
    assert dec.players == ["A1", "B1", "B1"]
    assert dec.violation == "double_touch" and dec.violation_index == 2


def test_serving_team_constrains_first_touch(config: PipelineConfig) -> None:
    p = _params(config)
    probs = _probs("A2", "A1")  # first touch looks like A2 but B serves
    dec = decode_rally(probs, [SIDES] * 2, "B", p)
    assert dec.players[0][0] == "B" and dec.players[1][0] == "A"


def test_assign_types_defense_after_attack() -> None:
    seq = [
        ("A1", "near"),
        ("B1", "far"),
        ("B2", "far"),
        ("B1", "far"),
        ("A2", "near"),
        ("A1", "near"),
    ]
    ev = [
        TouchEvent(i * 50, "turn", 1.0, (0.0, 0.0), player=p, side=s)
        for i, (p, s) in enumerate(seq)
    ]
    assign_types(ev, landing_side="far")
    assert [e.type for e in ev] == [
        TouchType.SERVE,
        TouchType.RECEPTION,
        TouchType.SET,
        TouchType.ATTACK,
        TouchType.DEFENSE,
        TouchType.ATTACK,
    ]
    assert ev[-1].crosses_net


# ----------------------------------------------------------------------------- body part
@pytest.mark.parametrize(
    ("contact", "kick", "part"),
    [
        ((0.0, -0.1, 1.72), None, BodyPart.HEAD),
        ((0.0, -0.1, 1.32), None, BodyPart.CHEST),
        ((0.27, -0.05, 1.50), None, BodyPart.SHOULDER),
        ((0.12, -0.12, 0.72), None, BodyPart.THIGH),
        ((0.12, 0.62, 0.88), "right", BodyPart.FOOT),
    ],
)
def test_body_part(
    config: PipelineConfig, contact: tuple[float, float, float], kick: str | None, part: BodyPart
) -> None:
    cam = synth.camera()
    x0, y0 = 4.0, 4.0
    kps = synth.skeleton_px(cam, x0, y0, kick)
    ball = cam.project(np.array([[x0 + contact[0], y0 + contact[1], contact[2]]]))[0]
    got, _ = classify_body_part(kps, (float(ball[0]), float(ball[1])), _params(config))
    assert got == part


def test_body_part_low_confidence_between_groups(config: PipelineConfig) -> None:
    cam = synth.camera()
    kps = synth.skeleton_px(cam, 4.0, 4.0)
    # Halfway between the chest point and the shoulder line.
    ball = cam.project(np.array([[4.1, 3.9, 1.40]]))[0]
    p = replace(_params(config), body_part_margin=0.5)
    _, low = classify_body_part(kps, (float(ball[0]), float(ball[1])), p)
    assert low


def test_shark_pose() -> None:
    cam = synth.camera()
    assert is_shark(synth.skeleton_px(cam, 4.0, 7.5, "shark"), 0.3)
    assert not is_shark(synth.skeleton_px(cam, 4.0, 7.5, "right"), 0.3)
