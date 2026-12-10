"""Coverage gap (spec): heatmaps of the two partners + where lost points landed.

"Most of the points you lost landed in the middle of the court, between you two."
For each point a team lost to a ball landing in on its side, the landing is "between" the
partners when it projects onto the middle 60% of the segment joining them and is at least
`coverage_gap_min_partner_dist_m` from both.
"""

from __future__ import annotations

import math

import numpy as np

from footvision.analytics.insights.base import InsightContext, InsightResult

RULE_ID = "coverage_gap"


def between(
    land: tuple[float, float], p: tuple[float, float], q: tuple[float, float], min_d: float
) -> bool:
    a, b, x = np.asarray(p), np.asarray(q), np.asarray(land)
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-6:
        return False
    t = float((x - a) @ ab / denom)
    return 0.2 <= t <= 0.8 and min(math.dist(land, p), math.dist(land, q)) >= min_d


class CoverageGap:
    rule_id = RULE_ID

    def evaluate(self, ctx: InsightContext) -> list[InsightResult]:
        out: list[InsightResult] = []
        for team in ("A", "B"):
            lost: list[int] = []
            gap: list[int] = []
            for r in ctx.events.rallies:
                if r.uncertain or r.end_reason != "ball_in" or r.landing_xy is None:
                    continue
                if r.winner_team is None or r.winner_team == team:
                    continue
                if ctx.side_of_team(r.end_frame, team) != (
                    "near" if r.landing_xy[1] < ctx.size_m else "far"
                ):
                    continue
                lost.append(r.rally_id)
                p = ctx.position(r.end_frame, f"{team}1")
                q = ctx.position(r.end_frame, f"{team}2")
                if p and q and between(r.landing_xy, p, q, ctx.cfg.coverage_gap_min_partner_dist_m):
                    gap.append(r.rally_id)
            if len(lost) < ctx.cfg.min_events or not gap:
                continue
            share = len(gap) / len(lost)
            if share < ctx.cfg.coverage_gap_min_share:
                continue
            out.append(
                InsightResult(
                    RULE_ID,
                    team,
                    {"lost": len(lost), "between": len(gap), "share_pct": round(100 * share)},
                    score=min(1.0, share * min(1.0, len(lost) / 8)),
                    rallies=gap,
                    template={
                        "he": "{who}: {between} מתוך {lost} הנקודות שהפסדתם ({share_pct}%) נחתו "
                        "באמצע המגרש, בין שניכם.",
                        "en": "{who}: {between} of the {lost} points you lost ({share_pct}%) "
                        "landed in the middle of the court, between you two.",
                    },
                )
            )
        return out
