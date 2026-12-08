"""`touches` stage (stub, Phase 2-4): touch detection, attribution and body-part classification.

Planned (spec "Touch detection" / "Attribution" / "Body part"):
* Candidate at frame t in IN_PLAY when the turn angle between v[t-k] and v[t+k]
  (`touches.k_frames`) exceeds `touches.min_turn_deg`, or the speed ratio leaves
  `touches.speed_ratio_range`, and the ball is within `touches.max_dist_bbox_ratio` x bbox
  height of a player's nearest keypoint. NMS over `touches.nms_window` frames.
* Attribution: local score s_p = sum_t c_{p,t} / (d_{p,t} + eps) over
  +-`touches.attribution_window` frames, then a rally-level Viterbi decode under the rules
  (`rules.max_touches_per_side`, `rules.no_consecutive_touch`, alternating partners).
* Body part from the closest keypoint group (head / shoulder / chest / foot).

Output: `match_events.json` (`footvision.schemas.MatchEvents`).
"""

from __future__ import annotations

from footvision.stages.base import StubStage


class TouchesStage(StubStage):
    name = "touches"
    inputs = ("ball", "players", "pose", "rally", "court")
    config_sections = ("touches", "rules", "court")
    phase = 2
