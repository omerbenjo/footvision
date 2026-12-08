"""`pose` stage (stub, Phase 3): RTMPose (`[pose]` extra, Apache-2.0) on each player crop.

Produces 17 COCO keypoints with per-point confidence, written into the `keypoints` column of
`players.parquet`. Per the spec's cost rules it runs only in +-10 frame windows around touch
candidates, not on every frame.
"""

from __future__ import annotations

from footvision.stages.base import StubStage


class PoseStage(StubStage):
    name = "pose"
    inputs = ("players",)
    config_sections = ("players",)
    phase = 3
