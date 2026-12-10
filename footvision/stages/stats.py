"""`stats` stage (Phase 4): per-player and per-pair statistics (`analytics.stats`).

Reads `match_events.json` and player positions, applies the user's name assignment
(`manual/players.json`) and touch corrections (`manual/touch_corrections.json`). Both are
external inputs: renaming or correcting re-runs only stats and insights.
"""

from __future__ import annotations

from pathlib import Path

from footvision.analytics.stats import StatsParams, compute_stats
from footvision.corrections import apply_corrections, corrections_path, load_corrections
from footvision.naming import assignment_path, load_assignment, remap_events, remap_players
from footvision.pipeline.dag import StageContext
from footvision.schemas import MatchEvents
from footvision.stages.base import BaseStage, read_json, write_json
from footvision.stages.players import read_players_parquet
from footvision.stages.probe import load_probe


class StatsStage(BaseStage):
    name = "stats"
    inputs = ("probe", "touches", "players")
    config_sections = ("stats", "court", "players")
    code_version = "1"
    phase = 4

    def external_inputs(self, ctx: StageContext) -> list[Path]:
        return [assignment_path(ctx.run_dir), corrections_path(ctx.run_dir)]

    def run(self, ctx: StageContext) -> Path:
        probe = load_probe(ctx.inputs["probe"])
        a = load_assignment(ctx.run_dir)
        events = remap_events(MatchEvents.model_validate(read_json(ctx.inputs["touches"])), a)
        events = apply_corrections(events, load_corrections(ctx.run_dir))
        players = remap_players(read_players_parquet(ctx.inputs["players"]), a)
        p = StatsParams(
            size_m=ctx.config.court.size_m,
            fps=probe.fps,
            cell_m=ctx.config.stats.heatmap_cell_m,
            max_step_frames=max(1, round(ctx.config.players.interp_max_gap_s * probe.fps)),
        )
        write_json(ctx.out_dir / "match_events.named.json", events.model_dump(mode="json"))
        return write_json(ctx.out_dir / "stats.json", compute_stats(events, players, p, a.names()))
