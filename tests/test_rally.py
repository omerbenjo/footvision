"""Bounces and the spec rally FSM on physically simulated ball trajectories."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footvision.config import PipelineConfig
from footvision.events.bounces import BounceParams, apply_bounces, detect_bounces
from footvision.events.rally import (
    FsmOutput,
    RallyParams,
    compress_states,
    provisional_winner,
    segment,
    team_on_side,
)
from tests import synth

R = synth.BALL_R
SERVE_SPOT = (4.0, -0.6, R)  # ball resting on the sand behind the near baseline


def _bounce_params(cfg: PipelineConfig) -> BounceParams:
    b = cfg.ball
    return BounceParams(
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


def _rally_params(cfg: PipelineConfig, **over: float) -> RallyParams:
    r = cfg.rally
    kw = {
        "fps": synth.FPS,
        "size_m": synth.S,
        "serve_still_s": r.serve_still_s,
        "serve_timeout_s": r.serve_timeout_s,
        "dead_after_lost_s": r.dead_after_lost_s,
        "dead_hold_s": r.dead_hold_s,
        "still_max_speed_mps": r.still_max_speed_mps,
        "serve_kick_min_speed_mps": r.serve_kick_min_speed_mps,
        "serve_zone_m": r.serve_zone_m,
        "net_stop_dist_m": r.net_stop_dist_m,
        "fallback_min_flight_s": r.fallback_min_flight_s,
        "radius_m": cfg.ball.radius_m,
    }
    kw.update(over)
    return RallyParams(**kw)  # type: ignore[arg-type]


def _run(
    pts: np.ndarray, cfg: PipelineConfig, players: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, FsmOutput]:
    m = synth.mapper()
    ball = synth.ball_table(pts)
    bounces = detect_bounces(ball, m, players, _bounce_params(cfg))
    ball = apply_bounces(ball, bounces)
    return ball, segment(ball, m, _rally_params(cfg))


def _serve_then(land: tuple[float, float], flight_s: float = 1.4) -> list[np.ndarray]:
    return [
        synth.rest(SERVE_SPOT, 2.0),
        synth.flight(SERVE_SPOT, (land[0], land[1], R), flight_s)[1:],
        synth.rest((land[0], land[1], R), 4.0),
    ]


def test_serve_and_bounce_in(config: PipelineConfig) -> None:
    pts = np.vstack(_serve_then((4.5, 13.5)))
    ball, out = _run(pts, config)
    assert ball["is_bounce"].sum() == 1
    land_frame = 120 + 84
    assert abs(int(ball.index[ball["is_bounce"]][0]) - land_frame) <= 1
    (r,) = out.rallies
    assert r.end_reason == "ball_in"
    assert r.serving_side == "near"
    assert abs(r.start_frame - 119) <= 2  # the serve kick
    assert abs(r.end_frame - land_frame) <= 1
    assert r.serve_ready_frame is not None and abs(r.serve_ready_frame - 29) <= 2
    assert (
        r.landing_xy is not None and np.hypot(r.landing_xy[0] - 4.5, r.landing_xy[1] - 13.5) < 0.2
    )
    assert r.landing_line_dist_m is not None and abs(r.landing_line_dist_m - 3.5) < 0.2
    timeline = [s["state"] for s in compress_states(out.states, list(range(len(out.states))))]
    assert timeline == ["IDLE", "SERVE_READY", "IN_PLAY", "DEAD", "IDLE"]


def test_bounce_out_and_provisional_winner(config: PipelineConfig) -> None:
    pts = np.vstack(_serve_then((9.6, 12.0)))
    _, out = _run(pts, config)
    (r,) = out.rallies
    assert r.end_reason == "ball_out"
    players = synth.players_table(synth.STANDARD_PLAYERS, len(pts))
    # Served from the near side (team A) and landed out beyond the far side: B wins.
    assert team_on_side(players, r.start_frame, "near", synth.S, 30) == "A"
    assert provisional_winner(r, players, synth.S, 30) == "B"


def test_ball_lost_mid_rally(config: PipelineConfig) -> None:
    fl = synth.flight(SERVE_SPOT, (4.0, 14.0, 3.0), 1.0)
    pts = np.vstack([synth.rest(SERVE_SPOT, 2.0), fl[1:], synth.hidden(4.0)])
    _, out = _run(pts, config)
    (r,) = out.rallies
    assert r.end_reason == "lost"
    assert r.end_frame == 120 + len(fl) - 2  # last visible frame


def test_serve_ready_times_out_without_kick(config: PipelineConfig) -> None:
    pts = np.vstack([synth.rest(SERVE_SPOT, 20.0), synth.hidden(1.0)])
    _, out = _run(pts, config)
    assert out.rallies == []
    assert any(t["why"] == "no kick within serve_timeout_s" for t in out.transitions)


def test_ball_resting_mid_court_is_not_serve_ready(config: PipelineConfig) -> None:
    mid = (4.0, 4.0, R)
    pts = np.vstack([synth.rest(mid, 2.0), synth.flight(mid, (4.0, 12.0, R), 1.2)[1:]])
    _, out = _run(pts, config)
    assert out.rallies == []
    assert set(out.states) == {"IDLE"}


def test_two_rallies(config: PipelineConfig) -> None:
    far_spot = (4.0, 2 * synth.S + 0.6, R)
    pts = np.vstack(
        [
            *_serve_then((4.5, 13.5)),
            synth.hidden(1.0),
            synth.rest(far_spot, 2.0),
            synth.flight(far_spot, (3.0, 3.0, R), 1.4)[1:],
            synth.rest((3.0, 3.0, R), 4.0),
        ]
    )
    _, out = _run(pts, config)
    assert [r.serving_side for r in out.rallies] == ["near", "far"]
    assert [r.end_reason for r in out.rallies] == ["ball_in", "ball_in"]


def test_kick_near_a_player_is_not_a_bounce(config: PipelineConfig) -> None:
    pts = np.vstack(_serve_then((4.5, 13.5)))
    players = synth.players_table({"B1": (4.6, 13.8)}, len(pts))
    m = synth.mapper()
    ball = synth.ball_table(pts)
    assert detect_bounces(ball, m, players, _bounce_params(config)) == []
    assert len(detect_bounces(ball, m, None, _bounce_params(config))) == 1


def test_ball_stopped_at_net(config: PipelineConfig) -> None:
    # Serve into the net: drops at the foot of the net and lies there.
    pts = np.vstack(
        [
            synth.rest(SERVE_SPOT, 2.0),
            synth.flight(SERVE_SPOT, (4.0, synth.S - 0.1, 1.2), 0.8)[1:],
            synth.rest((4.0, synth.S - 0.1, 1.2), 0.3),  # caught in the net
            np.linspace((4.0, synth.S - 0.1, 1.2), (4.0, synth.S - 0.1, R), 90),  # slides down
            synth.rest((4.0, synth.S - 0.1, R), 4.0),  # and lies at the foot of the net
        ]
    )
    _, out = _run(pts, config)
    (r,) = out.rallies
    assert r.end_reason == "net"


@pytest.mark.parametrize("flight_s", [1.0, 0.0])
def test_fallback_flight_start(config: PipelineConfig, flight_s: float) -> None:
    pts = np.vstack(
        [synth.hidden(1.0), synth.flight((4.0, 3.0, 2.0), (4.0, 13.0, R), 1.6), synth.hidden(3.0)]
    )
    m = synth.mapper()
    ball = synth.ball_table(pts)
    out = segment(ball, m, _rally_params(config, fallback_min_flight_s=flight_s))
    assert len(out.rallies) == (1 if flight_s else 0)
    if flight_s:
        assert out.rallies[0].start_kind == "flight"
