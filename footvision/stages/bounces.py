"""`bounces` stage (Phase 1, spec "Ball tracking" step 5): ball landings.

Writes the complete spec `ball.parquet` (positions from the `ball` stage plus `is_bounce`,
`court_x`, `court_y` on landings) and `bounces.json`. It needs player positions to reject
kicks near the sand, so it runs after `players` (ADR-0024).
"""

from __future__ import annotations

from pathlib import Path

from footvision.events.bounces import BounceParams, apply_bounces, detect_bounces
from footvision.pipeline.dag import StageContext
from footvision.stages.ball import read_ball_parquet, write_ball_parquet
from footvision.stages.base import BaseStage, write_json
from footvision.stages.common import load_mapper
from footvision.stages.players import read_players_parquet
from footvision.stages.probe import load_probe


class BouncesStage(BaseStage):
    name = "bounces"
    inputs = ("probe", "ball", "players", "court", "motion")
    config_sections = ("ball", "court")  # radius + bounce keys
    code_version = "1"
    phase = 1

    def run(self, ctx: StageContext) -> Path:
        cfg = ctx.config.ball
        probe = load_probe(ctx.inputs["probe"])
        ball = read_ball_parquet(ctx.inputs["ball"])
        players = read_players_parquet(ctx.inputs["players"])
        mapper = load_mapper(ctx.inputs["court"], ctx.inputs.get("motion"))
        bounces = detect_bounces(
            ball,
            mapper,
            players,
            BounceParams(
                fps=probe.fps,
                min_down_speed_mps=cfg.bounce_min_down_speed_mps,
                max_after_ratio=cfg.bounce_max_after_ratio,
                k=cfg.bounce_k_frames,
                nms_s=cfg.bounce_nms_s,
                min_player_dist_m=cfg.bounce_min_player_dist_m,
                radius_m=cfg.radius_m,
                size_m=ctx.config.court.size_m,
                max_out_m=cfg.bounce_max_out_m,
                bbox_margin=cfg.bounce_bbox_margin,
            ),
        )
        out = write_ball_parquet(apply_bounces(ball, bounces), ctx.out_dir / "ball.parquet")
        write_json(
            ctx.out_dir / "bounces.json",
            {
                "fps": probe.fps,
                "bounces": [
                    {
                        "frame": b.frame,
                        "court_xy": [round(b.court_xy[0], 3), round(b.court_xy[1], 3)],
                        "down_speed_mps": round(b.down_speed_mps, 2),
                        "player_dist_m": (
                            None if b.player_dist_m is None else round(b.player_dist_m, 3)
                        ),
                    }
                    for b in bounces
                ],
            },
        )
        return out
