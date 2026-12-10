"""Serve efficiency (spec): landing zone of the serve vs the rally result.

"Deep serves win more often than serves to the middle." Deep = landing within
`serve_deep_m` of the receiving side's baseline.
"""

from __future__ import annotations

from collections import defaultdict

from footvision.analytics.insights.base import InsightContext, InsightResult
from footvision.schemas import TouchType

RULE_ID = "serve_efficiency"


class ServeEfficiency:
    rule_id = RULE_ID

    def evaluate(self, ctx: InsightContext) -> list[InsightResult]:
        zones: dict[str, dict[str, list[tuple[bool, int]]]] = defaultdict(lambda: defaultdict(list))
        s = ctx.size_m
        for r in ctx.events.rallies:
            if r.uncertain or r.winner_team is None or not r.touches:
                continue
            t = r.touches[0]
            if t.type != TouchType.SERVE or t.ball_landing_xy is None:
                continue
            y = t.ball_landing_xy[1]
            to_baseline = y if y < s else 2 * s - y
            zone = "deep" if to_baseline <= ctx.cfg.serve_deep_m else "middle"
            zones[t.player][zone].append((r.winner_team == t.player[0], r.rally_id))
        out: list[InsightResult] = []
        for slot, z in zones.items():
            deep, mid = z.get("deep", []), z.get("middle", [])
            if len(deep) < ctx.cfg.min_events or len(mid) < ctx.cfg.min_events:
                continue
            pd_ = sum(w for w, _ in deep) / len(deep)
            pm = sum(w for w, _ in mid) / len(mid)
            if abs(pd_ - pm) < ctx.cfg.serve_min_diff:
                continue
            better, worse = ("deep", "middle") if pd_ > pm else ("middle", "deep")
            out.append(
                InsightResult(
                    RULE_ID,
                    slot,
                    {
                        "deep_n": len(deep),
                        "deep_win_pct": round(100 * pd_),
                        "middle_n": len(mid),
                        "middle_win_pct": round(100 * pm),
                        "better": better,
                        "worse": worse,
                    },
                    score=min(1.0, abs(pd_ - pm) * 1.5),
                    rallies=[rid for _, rid in (deep if better == "deep" else mid)],
                    template={
                        "he": "{who}: הגשות לעומק ניצחו {deep_win_pct}% מהנקודות ({deep_n} "
                        "הגשות), לעומת {middle_win_pct}% בהגשות לאמצע ({middle_n} הגשות).",
                        "en": "{who}: deep serves won {deep_win_pct}% of points ({deep_n} serves) "
                        "vs {middle_win_pct}% for serves to the middle ({middle_n} serves).",
                    },
                )
            )
        return out
