"""Degraded report (spec "reliability"): when a late stage fails (pose, candidates,
touches, stats, insights), the user still gets rallies, score and heatmaps.

Builds events with rallies only (no touches) from `rally/rallies.json`, then the regular
stats and report code; outputs go to `outputs/<video_id>/degraded/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from footvision.analytics.report import build_report, render_html
from footvision.analytics.stats import StatsParams, compute_stats
from footvision.config import PipelineConfig
from footvision.naming import load_assignment, remap_events, remap_players
from footvision.schemas import MatchEvents, Rally
from footvision.stages.base import read_json, write_json
from footvision.stages.players import read_players_parquet
from footvision.stages.probe import load_probe


def _xy(v: Any) -> tuple[float, float] | None:
    return None if v is None else (float(v[0]), float(v[1]))


def events_from_rallies(
    rallies: list[dict[str, Any]],
    video_id: str,
    pipeline_version: str,
    fps: float,
    cfg: PipelineConfig,
    low_reliability: bool,
) -> MatchEvents:
    out = []
    for r in rallies:
        line = r.get("landing_line_dist_m")
        out.append(
            Rally(
                rally_id=int(r["rally_id"]),
                start_frame=int(r["start_frame"]),
                end_frame=int(r["end_frame"]),
                serving_team=r.get("serving_team"),
                winner_team=r.get("winner_team"),
                end_reason=r.get("end_reason"),
                landing_xy=_xy(r.get("landing_xy")),
                landing_line_dist_m=line,
                uncertain=line is not None and float(line) <= cfg.stats.line_uncertain_m,
            )
        )
    return MatchEvents(
        video_id=video_id,
        pipeline_version=pipeline_version,
        fps=fps,
        rallies=out,
        court_size_m=cfg.court.size_m,
        low_reliability=low_reliability,
    )


def degraded_report(
    run_dir: Path, video_id: str, pipeline_version: str, cfg: PipelineConfig, failed: str
) -> Path:
    probe = load_probe(run_dir / "probe" / "probe.json")
    a = load_assignment(run_dir)
    rallies = read_json(run_dir / "rally" / "rallies.json")["rallies"]
    events = remap_events(
        events_from_rallies(
            rallies, video_id, pipeline_version, probe.fps, cfg, probe.low_reliability
        ),
        a,
    )
    players = remap_players(read_players_parquet(run_dir / "players" / "players.parquet"), a)
    p = StatsParams(
        size_m=cfg.court.size_m,
        fps=probe.fps,
        cell_m=cfg.stats.heatmap_cell_m,
        max_step_frames=max(1, round(cfg.players.interp_max_gap_s * probe.fps)),
    )
    stats = compute_stats(events, players, p, a.names())
    out = run_dir / "degraded"
    write_json(out / "match_events.named.json", events.model_dump(mode="json"))
    write_json(out / "stats.json", stats)
    report = build_report(stats, [], {"degraded": True, "failed_stage": failed})
    report["degraded"] = {"failed_stage": failed}
    (out / "report.html").parent.mkdir(parents=True, exist_ok=True)
    (out / "report.html").write_text(
        render_html(report, stats, cfg.insights.language), encoding="utf-8"
    )
    return write_json(out / "report.json", report)
