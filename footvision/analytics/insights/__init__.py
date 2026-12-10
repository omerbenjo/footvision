"""Insight rules (Phase 4): one module per rule (spec repo layout).

Each rule reads the events/stats and returns structured results (facts, score, rallies to
show). The wording layer (`footvision.analytics.wording`) turns the strongest 3-5 into
sentences; an LLM may phrase them but never adds numbers.
"""

from __future__ import annotations

from footvision.analytics.insights.attack_landing import AttackLanding
from footvision.analytics.insights.base import InsightContext, InsightResult, InsightRule
from footvision.analytics.insights.coverage_gap import CoverageGap
from footvision.analytics.insights.defensive_position import DefensivePosition
from footvision.analytics.insights.reception_quality import ReceptionQuality
from footvision.analytics.insights.serve_efficiency import ServeEfficiency

RULES: tuple[InsightRule, ...] = (
    CoverageGap(),
    ReceptionQuality(),
    ServeEfficiency(),
    DefensivePosition(),
    AttackLanding(),
)


def evaluate_all(ctx: InsightContext) -> list[InsightResult]:
    out: list[InsightResult] = []
    for rule in RULES:
        out += rule.evaluate(ctx)
    return out


def select(results: list[InsightResult], max_n: int) -> list[InsightResult]:
    """The strongest results, at most one per (rule, subject), at most `max_n`."""
    seen: set[tuple[str, str]] = set()
    out: list[InsightResult] = []
    for r in sorted(results, key=lambda r: -r.score):
        key = (r.rule_id, r.subject)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
        if len(out) == max_n:
            break
    return out


__all__ = ["RULES", "InsightContext", "InsightResult", "InsightRule", "evaluate_all", "select"]
