"""`touches` stage (Phase 3): verified, attributed and labelled touches -> `match_events.json`.

See `footvision.events.touches` for the algorithm (spec "Algorithm details: events").
`match_events.json` (`footvision.schemas.MatchEvents`) is the single source of truth for
stats and insights.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from footvision.events.touches import (
    Scene,
    TouchEvent,
    TouchParams,
    assign_types,
    classify_body_part,
    decode_rally,
    is_shark,
    local_probs,
    nms,
    outcome,
    verify,
)
from footvision.pipeline.dag import StageContext
from footvision.schemas import MatchEvents, Rally, Touch, TouchType
from footvision.stages.ball import read_ball_parquet
from footvision.stages.base import BaseStage, read_json, write_json
from footvision.stages.candidates import read_candidates
from footvision.stages.players import read_players_parquet
from footvision.stages.pose import read_pose_index
from footvision.stages.probe import load_probe


def _xy(v: Sequence[float] | None) -> tuple[float, float] | None:
    return None if v is None else (float(v[0]), float(v[1]))


def _side(y: float, size_m: float) -> str:
    return "near" if y < size_m else "far"


def build_rally(
    rally: Mapping[str, Any],
    cands: pd.DataFrame,
    ball: pd.DataFrame,
    scene: Scene,
    p: TouchParams,
) -> Rally:
    """All touch steps for one rally (verify, NMS, attribution, body part, type, outcome)."""
    rid = int(rally["rally_id"])
    mine = [
        {str(k): v for k, v in rec.items()}
        for rec in cands[cands["rally_id"] == rid].to_dict("records")
    ]
    events: list[TouchEvent] = nms(verify(mine, scene, p), p.nms_window)
    for e in events:
        e.probs = local_probs(e, ball, scene, p)
    sides = [{pid: scene.side(e.frame, pid) for pid in e.probs} for e in events]
    serving = rally.get("serving_team")
    dec = decode_rally([e.probs for e in events], sides, serving, p)
    for e, pid, sd in zip(events, dec.players, sides, strict=True):
        e.player, e.side = pid, sd.get(pid)
        row = scene.player_row(e.frame, pid, search=p.body_part_frames)
        if row is not None:
            e.court_xy = (float(row["cx"]), float(row["cy"]))
        kp = scene.keypoints(e.frame, pid, search=p.body_part_frames)
        if kp is not None:
            e.body_part, e.body_part_low_confidence = classify_body_part(kp[1], e.ball_xy, p)
        else:
            e.body_part_low_confidence = True
    if dec.violation_index is not None:
        events = events[: dec.violation_index + 1]

    land = _xy(rally.get("landing_xy"))
    reason = rally.get("end_reason")
    if land is not None:
        landing_side: str | None = _side(land[1], p.size_m)
    elif reason == "net" and events:
        landing_side = events[-1].side  # stopped at the net: it did not cross
    else:
        landing_side = None
    assign_types(events, landing_side)
    for i, e in enumerate(events):
        if e.type == TouchType.ATTACK and e.court_xy is not None and e.player is not None:
            kp = scene.keypoints(e.frame, e.player, search=p.body_part_frames)
            near_net = abs(e.court_xy[1] - p.size_m) <= p.shark_max_net_dist_m
            e.shark = bool(kp is not None and near_net and is_shark(kp[1], p.keypoint_min_conf))
        if e.type in (TouchType.SERVE, TouchType.ATTACK):
            if i == len(events) - 1 and land is not None and dec.violation is None:
                e.ball_landing_xy, e.landing_source = land, "bounce"
            elif i + 1 < len(events) and events[i + 1].court_xy is not None and e.crosses_net:
                e.ball_landing_xy, e.landing_source = events[i + 1].court_xy, "receiver"

    out = outcome(rally, events, landing_side, dec.violation, dec.violation_index, p)
    if serving is None and events and events[0].player:
        serving = events[0].player[0]
    touches = [
        Touch(
            frame=e.frame,
            player=e.player or "A1",
            type=e.type,
            body_part=e.body_part,
            court_xy=e.court_xy,
            ball_landing_xy=e.ball_landing_xy,
            confidence=round(e.probs.get(e.player or "", 0.0), 4),
            touch_id=f"{rid}-{i + 1}",
            body_part_low_confidence=e.body_part_low_confidence,
            shark=e.shark,
            crosses_net=e.crosses_net,
            kind=e.kind,
            landing_source=e.landing_source,
            probs={k: round(v, 4) for k, v in e.probs.items()},
        )
        for i, e in enumerate(events)
        if e.player is not None
    ]
    return Rally(
        rally_id=rid,
        start_frame=int(rally["start_frame"]),
        end_frame=out.end_frame,
        serving_team=serving,
        winner_team=out.winner_team,
        end_reason=out.end_reason,
        touches=touches,
        landing_xy=land,
        landing_line_dist_m=rally.get("landing_line_dist_m"),
        uncertain=out.uncertain,
        fault=out.fault,
    )


def touch_params(ctx: StageContext, fps: float) -> TouchParams:
    t = ctx.config.touches
    return TouchParams(
        fps=fps,
        size_m=ctx.config.court.size_m,
        max_dist_bbox_ratio=t.max_dist_bbox_ratio,
        nms_window=t.nms_window,
        attribution_window=t.attribution_window,
        eps=t.attribution_eps,
        keypoint_min_conf=t.keypoint_min_conf,
        body_part_margin=t.body_part_margin,
        body_part_frames=t.body_part_frames,
        foot_extension=t.foot_extension,
        shark_max_net_dist_m=t.shark_max_net_dist_m,
        max_touches_per_side=ctx.config.rules.max_touches_per_side,
        no_consecutive_touch=ctx.config.rules.no_consecutive_touch,
        violation_min_prob=t.violation_min_prob,
        line_uncertain_m=ctx.config.stats.line_uncertain_m,
    )


class TouchesStage(BaseStage):
    name = "touches"
    inputs = ("probe", "bounces", "players", "pose", "candidates", "rally")
    config_sections = ("touches", "rules", "court", "stats")
    code_version = "1"
    phase = 3

    def run(self, ctx: StageContext) -> Path:
        probe = load_probe(ctx.inputs["probe"])
        ball = read_ball_parquet(ctx.inputs["bounces"])
        players = read_players_parquet(ctx.inputs["players"])
        scene = Scene(players, read_pose_index(ctx.inputs["pose"]), ctx.config.court.size_m)
        cands = read_candidates(ctx.inputs["candidates"])
        rallies = read_json(ctx.inputs["rally"])["rallies"]
        p = touch_params(ctx, probe.fps)
        events = MatchEvents(
            video_id=ctx.video.video_id,
            pipeline_version=ctx.pipeline_version,
            fps=probe.fps,
            rallies=[build_rally(r, cands, ball, scene, p) for r in rallies],
            court_size_m=ctx.config.court.size_m,
            low_reliability=probe.low_reliability,
        )
        return write_json(ctx.out_dir / "match_events.json", events.model_dump(mode="json"))
