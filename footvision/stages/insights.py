"""`insights` stage (Phase 4): rules -> 3-5 strongest insights -> wording -> clips -> report.

Outputs: `insights.json`, `clips/*.mp4` (bystanders blurred), `report.json`, `report.html`.
Changing an insight rule re-runs only `stats` and `insights` (spec): no GPU stage depends
on them.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from footvision.analytics.clips import ClipError, cut_clip
from footvision.analytics.insights import InsightContext, evaluate_all, select
from footvision.analytics.report import build_report, render_html
from footvision.analytics.wording import word_insights
from footvision.naming import load_assignment, remap_players
from footvision.pipeline.dag import StageContext
from footvision.schemas import MatchEvents
from footvision.stages.base import BaseStage, read_json, write_json
from footvision.stages.players import read_players_parquet
from footvision.stages.probe import load_probe

log = logging.getLogger(__name__)


class InsightsStage(BaseStage):
    name = "insights"
    inputs = ("probe", "stats", "players")
    config_sections = ("insights", "court")
    code_version = "1"
    phase = 4

    def run(self, ctx: StageContext) -> Path:
        cfg = ctx.config.insights
        probe = load_probe(ctx.inputs["probe"])
        stats = read_json(ctx.inputs["stats"])
        events = MatchEvents.model_validate(
            read_json(ctx.inputs["stats"].with_name("match_events.named.json"))
        )
        players = remap_players(
            read_players_parquet(ctx.inputs["players"]), load_assignment(ctx.run_dir)
        )
        ictx = InsightContext(events, stats, players, ctx.config.court.size_m, probe.fps, cfg)
        results = select(evaluate_all(ictx), cfg.max_insights)
        worded, meta = word_insights(results, cfg, stats["names"])
        others_path = ctx.inputs["players"].with_name("others.parquet")
        others = (
            pd.read_parquet(others_path)
            if others_path.is_file()
            else pd.DataFrame(columns=["frame", "x1", "y1", "x2", "y2", "conf"])
        )
        pad = round(cfg.clip_pad_s * probe.fps)
        insights: list[dict[str, Any]] = []
        for r, w in zip(results, worded, strict=True):
            clips: list[dict[str, Any]] = []
            for rid in r.rallies[: cfg.max_clips_per_insight] if cfg.clips else []:
                rally = ictx.rally(rid)
                start = max(0, rally.start_frame - pad)
                end = min(probe.n_frames - 1, rally.end_frame + pad)
                rel = f"clips/{w.id}_r{rid}.mp4"
                try:
                    cut_clip(ctx.video.path, start, end, probe.fps, others, ctx.out_dir / rel)
                except ClipError as exc:
                    log.warning("clip for rally %d skipped: %s", rid, exc)
                    continue
                clips.append({"rally_id": rid, "start_frame": start, "end_frame": end, "path": rel})
            insights.append({**w.to_json(), **r.to_json(), "clips": clips})
        if len(insights) < cfg.min_insights:
            log.warning(
                "only %d insights (spec asks for %d-%d): not enough events in this match",
                len(insights),
                cfg.min_insights,
                cfg.max_insights,
            )
        write_json(ctx.out_dir / "insights.json", {"insights": insights, "wording": meta})
        report = build_report(stats, insights, meta)
        write_json(ctx.out_dir / "report.json", report)
        (ctx.out_dir / "report.html").write_text(
            render_html(report, stats, cfg.language), encoding="utf-8"
        )
        return ctx.out_dir / "report.json"
