"""`rally` stage (Phase 1): spec rally state machine (`footvision.events.rally`).

Replaces the Phase 0 port of upstream's DEAD/SUSTAIN/RALLY detector (ADR-0010 -> ADR-0024):
footvolley adds SERVE_READY (ball resting on the sand before every serve), which is the most
reliable rally start. Output `rallies.json`: rallies with serve side/team, end reason,
landing point and a provisional winner, plus the per-frame state timeline.
"""

from __future__ import annotations

from pathlib import Path

from footvision.events.rally import (
    RallyParams,
    compress_states,
    provisional_winner,
    segment,
    team_on_side,
)
from footvision.pipeline.dag import StageContext
from footvision.schemas import RallyState
from footvision.stages.ball import read_ball_parquet
from footvision.stages.base import BaseStage, write_json
from footvision.stages.common import load_mapper
from footvision.stages.players import read_players_parquet
from footvision.stages.probe import load_probe


class RallyStage(BaseStage):
    name = "rally"
    inputs = ("probe", "bounces", "players", "court", "motion")
    config_sections = ("rally", "court", "ball")
    code_version = "2"
    phase = 1

    def run(self, ctx: StageContext) -> Path:
        cfg = ctx.config.rally
        probe = load_probe(ctx.inputs["probe"])
        ball = read_ball_parquet(ctx.inputs["bounces"])
        players = read_players_parquet(ctx.inputs["players"])
        mapper = load_mapper(ctx.inputs["court"], ctx.inputs.get("motion"))
        size = ctx.config.court.size_m
        res = segment(
            ball,
            mapper,
            RallyParams(
                fps=probe.fps,
                size_m=size,
                serve_still_s=cfg.serve_still_s,
                serve_timeout_s=cfg.serve_timeout_s,
                dead_after_lost_s=cfg.dead_after_lost_s,
                dead_hold_s=cfg.dead_hold_s,
                still_max_speed_mps=cfg.still_max_speed_mps,
                serve_kick_min_speed_mps=cfg.serve_kick_min_speed_mps,
                serve_zone_m=cfg.serve_zone_m,
                net_stop_dist_m=cfg.net_stop_dist_m,
                fallback_min_flight_s=cfg.fallback_min_flight_s,
                radius_m=ctx.config.ball.radius_m,
            ),
        )
        window = round(cfg.team_side_window_s * probe.fps)
        for r in res.rallies:
            if r.serving_side is not None:
                frame = r.serve_ready_frame if r.serve_ready_frame is not None else r.start_frame
                r.serving_team = team_on_side(players, frame, r.serving_side, size, window)
            r.winner_team = provisional_winner(r, players, size, window)
        return write_json(
            ctx.out_dir / "rallies.json",
            {
                "fps": probe.fps,
                "states": [s.value for s in RallyState],
                "rallies": [r.to_json() for r in res.rallies],
                "timeline": compress_states(res.states, ball["frame"].astype(int).tolist()),
                "transitions": res.transitions,
            },
        )
