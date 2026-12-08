"""`players` stage (stub, Phase 3): RF-DETR person detection + ByteTrack + position re-ID.

Planned (spec "Players"):
1. RF-DETR (`[players]` extra, Apache-2.0) detects people with confidence >= `players.det_conf`.
2. Keep detections whose foot point (bottom-centre of the bbox), projected through H, lies
   inside the court polygon plus `players.court_margin_m`.
3. ByteTrack (supervision) links detections; keep the 4 longest tracks per rally; team by
   side of the net.
4. Position re-ID: a track lost and a new one appearing within `players.reid_max_gap_s` on
   the same side within `players.reid_max_dist_m` are merged (Hungarian when both of a team
   vanish together).
5. One-Euro smoothing of foot positions; speed above `players.max_speed_mps` = tracking jump.

Output: `players.parquet` with `footvision.schemas.PLAYERS_SCHEMA`.
"""

from __future__ import annotations

from footvision.stages.base import StubStage


class PlayersStage(StubStage):
    name = "players"
    inputs = ("probe", "court")
    config_sections = ("players", "court")
    phase = 3
