"""Metric definitions and MVP targets (spec "Success metrics and evaluation").

Targets are the spec's initial estimates; update them after the baseline on real footage.
Implementations: `evaluation.ball` and `evaluation.events`; runner: `evaluation.harness`.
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

METRICS = {
    "rally": (RALLY,),
    "touches": (TOUCHES, ATTRIBUTION, BODY_PART),
    "players": (PLAYERS, COURT),
}
