"""`insights` stage (stub, Phase 4): rule-based insights; an LLM only words the rule results."""

from __future__ import annotations

from footvision.stages.base import StubStage


class InsightsStage(StubStage):
    name = "insights"
    inputs = ("stats",)
    config_sections = ()
    phase = 4
