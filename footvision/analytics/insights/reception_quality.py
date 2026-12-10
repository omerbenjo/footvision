"""Reception quality (spec): the distance the partner covers to reach the set.

"After a chest reception your partner runs on average twice as far as after a foot
reception." Per receiving player and body part: mean distance the partner travelled between
the reception and their set. The insight compares the worst and best body parts.
"""

from __future__ import annotations

from collections import defaultdict

from footvision.analytics.insights.base import InsightContext, InsightResult
from footvision.analytics.stats import distance
from footvision.schemas import TouchType

RULE_ID = "reception_quality"
MAX_STEP_FRAMES = 30


class ReceptionQuality:
    rule_id = RULE_ID

    def evaluate(self, ctx: InsightContext) -> list[InsightResult]:
        runs: dict[str, dict[str, list[tuple[float, int]]]] = defaultdict(lambda: defaultdict(list))
        for r in ctx.events.rallies:
            for i, t in enumerate(r.touches[:-1]):
                nxt = r.touches[i + 1]
                if t.type != TouchType.RECEPTION or nxt.type != TouchType.SET:
                    continue
                if nxt.player == t.player or nxt.player[0] != t.player[0]:
                    continue
                rows = ctx.players[
                    (ctx.players["player_id"] == nxt.player)
                    & ctx.players["frame"].between(t.frame, nxt.frame)
                ]
                runs[t.player][t.body_part.value].append(
                    (distance(rows, MAX_STEP_FRAMES), r.rally_id)
                )
        out: list[InsightResult] = []
        for slot, parts in runs.items():
            means = {
                part: (sum(d for d, _ in v) / len(v), v)
                for part, v in parts.items()
                if len(v) >= ctx.cfg.min_events
            }
            if len(means) < 2:
                continue
            hi = max(means, key=lambda k: means[k][0])
            lo = min(means, key=lambda k: means[k][0])
            if means[lo][0] <= 0.1:
                continue
            ratio = means[hi][0] / means[lo][0]
            if ratio < ctx.cfg.reception_min_ratio:
                continue
            partner = f"{slot[0]}{'2' if slot[1] == '1' else '1'}"
            out.append(
                InsightResult(
                    RULE_ID,
                    slot,
                    {
                        "part_hi": hi,
                        "part_lo": lo,
                        "run_hi_m": round(means[hi][0], 1),
                        "run_lo_m": round(means[lo][0], 1),
                        "ratio": round(ratio, 1),
                        "n_hi": len(means[hi][1]),
                        "n_lo": len(means[lo][1]),
                        "partner": partner,
                    },
                    score=min(1.0, (ratio - 1.0) / 2.0),
                    rallies=[rid for _, rid in means[hi][1]],
                    template={
                        "he": "{who}: אחרי קבלה ב-{part_hi} השותף רץ בממוצע {run_hi_m} מ' עד "
                        "ההכנה, פי {ratio} מאשר אחרי קבלה ב-{part_lo} ({run_lo_m} מ').",
                        "en": "{who}: after a {part_hi} reception your partner runs {run_hi_m} m "
                        "on average to set, {ratio}x more than after a {part_lo} reception "
                        "({run_lo_m} m).",
                    },
                )
            )
        return out
