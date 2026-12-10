"""`candidates` stage (Phase 3): kinematic touch candidates per rally (ADR-0022).

Direction / speed changes of the ball (`events.candidates`) inside each rally, plus occluded
contacts, kept only near some player's bbox. Output `candidates.parquet` and
`candidates.json` with the frame clusters that the `pose` stage covers.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from footvision.events.candidates import (
    CANDIDATE_COLUMNS,
    CandidateParams,
    clusters,
    rally_candidates,
)
from footvision.pipeline.dag import StageContext
from footvision.stages.ball import read_ball_parquet
from footvision.stages.base import BaseStage, read_json, write_json
from footvision.stages.common import px_scale
from footvision.stages.players import read_players_parquet
from footvision.stages.probe import load_probe


def read_candidates(path: Path) -> pd.DataFrame:
    df: pd.DataFrame = pd.read_parquet(path)
    return df


class CandidatesStage(BaseStage):
    name = "candidates"
    inputs = ("probe", "bounces", "players", "rally")
    config_sections = ("touches",)
    code_version = "1"
    phase = 3

    def run(self, ctx: StageContext) -> Path:
        cfg = ctx.config.touches
        probe = load_probe(ctx.inputs["probe"])
        ball = read_ball_parquet(ctx.inputs["bounces"])
        players = read_players_parquet(ctx.inputs["players"])
        rallies = read_json(ctx.inputs["rally"])["rallies"]
        p = CandidateParams(
            k=cfg.k_frames,
            min_turn_deg=cfg.min_turn_deg,
            ratio_lo=cfg.speed_ratio_range[0],
            ratio_hi=cfg.speed_ratio_range[1],
            min_speed_px_f=cfg.min_ball_speed_px_s * px_scale(probe.height) / probe.fps,
            occlusion_max_gap=cfg.occlusion_max_gap_frames,
            bbox_margin=cfg.candidate_bbox_margin,
        )
        rows: list[dict[str, object]] = []
        for r in rallies:
            rows += rally_candidates(
                ball, players, int(r["rally_id"]), int(r["start_frame"]), int(r["end_frame"]), p
            )
        df = pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)
        out = ctx.out_dir / "candidates.parquet"
        df.to_parquet(out, index=False)
        frames = [int(f) for f in df["frame"]]
        write_json(
            ctx.out_dir / "candidates.json",
            {
                "count": len(df),
                "by_kind": {str(k): int(v) for k, v in df["kind"].value_counts().items()},
                "clusters": [list(c) for c in clusters(frames, cfg.nms_window)],
            },
        )
        return out
