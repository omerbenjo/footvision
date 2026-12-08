"""Stage registry. Order matters only for deterministic topological sorting."""

from __future__ import annotations

from footvision.pipeline.dag import Stage
from footvision.stages.ball import BallStage
from footvision.stages.bounces import BouncesStage
from footvision.stages.candidates import CandidatesStage
from footvision.stages.court import CourtStage
from footvision.stages.insights import InsightsStage
from footvision.stages.motion import MotionStage
from footvision.stages.players import PlayersStage
from footvision.stages.pose import PoseStage
from footvision.stages.probe import ProbeStage
from footvision.stages.rally import RallyStage
from footvision.stages.stats import StatsStage
from footvision.stages.touches import TouchesStage


def all_stages() -> list[Stage]:
    return [
        ProbeStage(),
        CourtStage(),
        MotionStage(),
        BallStage(),
        PlayersStage(),
        BouncesStage(),
        RallyStage(),
        CandidatesStage(),
        PoseStage(),
        TouchesStage(),
        StatsStage(),
        InsightsStage(),
    ]


STAGE_NAMES = tuple(s.name for s in all_stages())
