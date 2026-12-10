"""Attack landing (spec): spread of where the player's attacks land.

"70% of your attacks land in the front-left corner." Zones: 3 depths from the net (front /
middle / back third of the opponents' half) x 3 widths (left / centre / right as seen by the
attacker). A dominant zone means the attack is predictable.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from footvision.analytics.insights.base import InsightContext, InsightResult
from footvision.schemas import TouchType

RULE_ID = "attack_landing"
DEPTH = ("front", "middle", "back")
WIDTH = ("left", "centre", "right")


def zone(xy: tuple[float, float], attacker_side: str, size_m: float) -> str:
    x, y = xy
    depth = min(2, max(0, int(abs(y - size_m) / (size_m / 3))))
    # The attacker faces the other half: on the near side "left" is small x, on the far side
    # the attacker faces the camera and "left" is large x.
    u = x / size_m if attacker_side == "near" else 1.0 - x / size_m
    width = min(2, max(0, int(u * 3)))
    return f"{DEPTH[depth]}-{WIDTH[width]}"


class AttackLanding:
    rule_id = RULE_ID

    def evaluate(self, ctx: InsightContext) -> list[InsightResult]:
        zones: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for r in ctx.events.rallies:
            for t in r.touches:
                if t.type != TouchType.ATTACK or t.ball_landing_xy is None or t.court_xy is None:
                    continue
                side = "near" if t.court_xy[1] < ctx.size_m else "far"
                zones[t.player].append((zone(t.ball_landing_xy, side, ctx.size_m), r.rally_id))
        out: list[InsightResult] = []
        for slot, v in zones.items():
            if len(v) < ctx.cfg.min_events + 1:
                continue
            top, count = Counter(z for z, _ in v).most_common(1)[0]
            share = count / len(v)
            if share < ctx.cfg.attack_min_share:
                continue
            out.append(
                InsightResult(
                    RULE_ID,
                    slot,
                    {"n": len(v), "zone": top, "count": count, "share_pct": round(100 * share)},
                    score=min(1.0, share * min(1.0, len(v) / 6)),
                    rallies=[rid for z, rid in v if z == top],
                    template={
                        "he": "{who}: {share_pct}% מההתקפות שלך ({count} מתוך {n}) נוחתות "
                        "באזור {zone} של המגרש: קל ליריב לקרוא אותן.",
                        "en": "{who}: {share_pct}% of your attacks ({count} of {n}) land in the "
                        "{zone} zone: easy for the opponents to read.",
                    },
                )
            )
        return out
