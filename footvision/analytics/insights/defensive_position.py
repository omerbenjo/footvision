"""Defensive position (spec): where the player stands when the opponent attacks.

"In defense you stand on average 1.5 m too close to the net." "Too close" is measured
against where the opponents' attacks on this side actually landed (or were received),
so the reference comes from the match itself.
"""

from __future__ import annotations

from collections import defaultdict

from footvision.analytics.insights.base import InsightContext, InsightResult
from footvision.schemas import TouchType

RULE_ID = "defensive_position"


class DefensivePosition:
    rule_id = RULE_ID

    def evaluate(self, ctx: InsightContext) -> list[InsightResult]:
        stand: dict[str, list[tuple[float, int]]] = defaultdict(list)
        land: dict[str, list[float]] = defaultdict(list)
        for r in ctx.events.rallies:
            for t in r.touches:
                if t.type != TouchType.ATTACK or not t.crosses_net:
                    continue
                defenders = [s for s in ("A1", "A2", "B1", "B2") if s[0] != t.player[0]]
                if t.ball_landing_xy is not None:
                    for d in defenders:
                        land[d].append(ctx.net_dist(t.ball_landing_xy[1]))
                for d in defenders:
                    pos = ctx.position(t.frame, d, search=5)
                    if pos is not None:
                        stand[d].append((ctx.net_dist(pos[1]), r.rally_id))
        out: list[InsightResult] = []
        for slot, v in stand.items():
            if len(v) < ctx.cfg.min_events or len(land[slot]) < ctx.cfg.min_events:
                continue
            mean_pos = sum(d for d, _ in v) / len(v)
            mean_land = sum(land[slot]) / len(land[slot])
            diff = mean_pos - mean_land
            if abs(diff) < ctx.cfg.defense_min_diff_m:
                continue
            out.append(
                InsightResult(
                    RULE_ID,
                    slot,
                    {
                        "n": len(v),
                        "stand_net_m": round(mean_pos, 1),
                        "landing_net_m": round(mean_land, 1),
                        "diff_m": round(abs(diff), 1),
                        "direction": "close" if diff < 0 else "far",
                    },
                    score=min(1.0, abs(diff) / 3.0),
                    rallies=[rid for _, rid in v],
                    template={
                        "he": "{who}: בהגנה אתה עומד בממוצע {stand_net_m} מ' מהרשת, אבל "
                        "ההתקפות של היריב נוחתות בממוצע {landing_net_m} מ' ממנה ({diff_m} מ' "
                        "הפרש, {n} התקפות).",
                        "en": "{who}: on defense you stand {stand_net_m} m from the net on "
                        "average, but the opponents' attacks land {landing_net_m} m from it "
                        "({diff_m} m apart, {n} attacks).",
                    },
                )
            )
        return out
