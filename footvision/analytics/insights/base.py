"""Insight rule plumbing: context in, structured result out.

A rule never writes prose for the report directly: it returns numbers (`facts`) and a
template sentence. The wording layer may rephrase with an LLM, but every number in the
final text must come from `facts` (checked), and players are referred to by slot labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import pandas as pd

from footvision.config import InsightsConfig
from footvision.schemas import MatchEvents, Rally


@dataclass(frozen=True)
class InsightContext:
    events: MatchEvents
    stats: dict[str, Any]
    players: pd.DataFrame  # frame, player_id, team, cx, cy (final slots)
    size_m: float
    fps: float
    cfg: InsightsConfig

    def rally(self, rid: int) -> Rally:
        return next(r for r in self.events.rallies if r.rally_id == rid)

    def position(self, frame: int, slot: str, search: int = 30) -> tuple[float, float] | None:
        rows = self.players[
            (self.players["player_id"] == slot)
            & (self.players["frame"].between(frame - search, frame + search))
        ]
        if rows.empty:
            return None
        r = rows.iloc[int((rows["frame"] - frame).abs().to_numpy().argmin())]
        return float(r["cx"]), float(r["cy"])

    def side_of_team(self, frame: int, team: str) -> str | None:
        ys = [p[1] for s in (f"{team}1", f"{team}2") if (p := self.position(frame, s)) is not None]
        if not ys:
            return None
        return "near" if sum(ys) / len(ys) < self.size_m else "far"

    def net_dist(self, y: float) -> float:
        return abs(y - self.size_m)


@dataclass
class InsightResult:
    rule_id: str
    subject: str  # slot (A1..B2) or team (A/B)
    facts: dict[str, Any]
    score: float  # 0..1, used to pick the 3-5 strongest
    rallies: list[int] = field(default_factory=list)  # rally ids that illustrate it
    template: dict[str, str] = field(default_factory=dict)  # lang -> sentence with {facts}

    def text(self, lang: str, names: dict[str, str]) -> str:
        return self.template[lang].format(**self.facts, **_name_fields(self.subject, names))

    def to_json(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "subject": self.subject,
            "facts": self.facts,
            "score": round(self.score, 3),
            "rallies": self.rallies,
        }


def _name_fields(subject: str, names: dict[str, str]) -> dict[str, str]:
    if len(subject) == 2:
        return {"who": names.get(subject, subject)}
    pair = " & ".join(names.get(f"{subject}{i}", f"{subject}{i}") for i in (1, 2))
    return {"who": pair}


class InsightRule(Protocol):
    rule_id: str

    def evaluate(self, ctx: InsightContext) -> list[InsightResult]: ...
