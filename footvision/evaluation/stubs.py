"""Metric definitions for later phases (spec "Success metrics and evaluation").

Interfaces only; each raises NotImplementedError until its phase lands. MVP targets are the
spec's initial estimates and get updated after the Phase 0 baseline.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MetricSpec:
    component: str
    metric: str
    target: str
    phase: int


RALLY = MetricSpec(
    "Rally segmentation",
    "mean IoU between predicted and annotated rally boundaries (start/end frames), "
    "each GT rally matched to its best-overlapping prediction",
    ">= 0.85",
    2,
)
TOUCHES = MetricSpec(
    "Touch detection",
    "F1 with a touch counted correct within +-3 frames of an annotated touch",
    ">= 0.80",
    2,
)
ATTRIBUTION = MetricSpec(
    "Touch -> player attribution", "accuracy over correctly detected touches", ">= 0.85", 3
)
BODY_PART = MetricSpec(
    "Body-part classification", "accuracy over 4 classes (foot/chest/head/shoulder)", ">= 0.75", 3
)
PLAYERS = MetricSpec("Player tracking", "ID switches per rally", "<= 0.2", 3)
COURT = MetricSpec(
    "Court mapping", "position error on known check points on the sand", "<= 30 cm", 3
)

LATER_PHASE_METRICS = {
    "rally": (RALLY,),
    "touches": (TOUCHES, ATTRIBUTION, BODY_PART),
    "players": (PLAYERS, COURT),
}


def evaluate_rally(*_args: object) -> float:
    raise NotImplementedError(RALLY.metric)


def evaluate_touches(*_args: object) -> dict[str, float]:
    raise NotImplementedError(TOUCHES.metric)


def evaluate_players(*_args: object) -> dict[str, float]:
    raise NotImplementedError(PLAYERS.metric)
