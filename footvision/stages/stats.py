"""`stats` stage (stub, Phase 4): per-player and per-pair statistics from match_events.json."""

from __future__ import annotations

from footvision.stages.base import StubStage


class StatsStage(StubStage):
    name = "stats"
    inputs = ("touches", "players", "court")
    config_sections = ()
    phase = 4
