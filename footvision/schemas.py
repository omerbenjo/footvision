"""On-disk schemas for stage artefacts (spec: "פירוט אלגוריתמי")."""

from __future__ import annotations

from enum import StrEnum

import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field

# ----------------------------------------------------------------------------- ball.parquet
# Spec columns: frame, visible, x_px, y_px, vx, vy, is_bounce, court_x, court_y.
# `conf`, `outlier` and `interpolated` are additive columns (DECISIONS.md ADR-0009).
# Pixel positions are NaN when not visible; court_x/court_y are only set on bounces.
# vx, vy are in pixels per second (image y grows downwards).
BALL_SCHEMA = pa.schema(
    [
        pa.field("frame", pa.int64(), nullable=False),
        pa.field("visible", pa.bool_(), nullable=False),
        pa.field("x_px", pa.float64()),
        pa.field("y_px", pa.float64()),
        pa.field("vx", pa.float64()),
        pa.field("vy", pa.float64()),
        pa.field("is_bounce", pa.bool_(), nullable=False),
        pa.field("court_x", pa.float64()),
        pa.field("court_y", pa.float64()),
        pa.field("conf", pa.float64()),
        pa.field("outlier", pa.bool_(), nullable=False),
        pa.field("interpolated", pa.bool_(), nullable=False),
    ]
)

# ----------------------------------------------------------------------------- players.parquet
# Spec columns: frame, player_id, team, bbox, foot_court_xy, speed, keypoints[17x3].
# `keypoints` stays null here: pose runs only around touch candidates (pose.parquet,
# ADR-0022). track_id, conf, interpolated, reid_uncertain are additive (ADR-0021).
PLAYERS_SCHEMA = pa.schema(
    [
        pa.field("frame", pa.int64(), nullable=False),
        pa.field("player_id", pa.string(), nullable=False),  # A1 / A2 / B1 / B2
        pa.field("team", pa.string(), nullable=False),  # A / B
        pa.field("bbox", pa.list_(pa.float64(), 4)),  # x1, y1, x2, y2 in pixels
        pa.field("foot_court_xy", pa.list_(pa.float64(), 2)),  # metres, One-Euro smoothed
        pa.field("speed", pa.float64()),  # m/s
        pa.field("keypoints", pa.list_(pa.list_(pa.float64(), 3), 17)),  # COCO x, y, conf
        pa.field("track_id", pa.int64(), nullable=False),  # ByteTrack id
        pa.field("conf", pa.float64()),  # detector confidence (interpolated on fill rows)
        pa.field("interpolated", pa.bool_(), nullable=False),
        pa.field("reid_uncertain", pa.bool_(), nullable=False),  # slot link was a guess
    ]
)

# ----------------------------------------------------------------------------- others.parquet
# People detected who are not one of the four players: blurred in clips (privacy).
OTHERS_SCHEMA = pa.schema(
    [
        pa.field("frame", pa.int64(), nullable=False),
        pa.field("x1", pa.float64()),
        pa.field("y1", pa.float64()),
        pa.field("x2", pa.float64()),
        pa.field("y2", pa.float64()),
        pa.field("conf", pa.float64()),
    ]
)

# ----------------------------------------------------------------------------- pose.parquet
# RTMPose keypoints for players near touch candidates (COCO-17 order, pixels + score).
POSE_SCHEMA = pa.schema(
    [
        pa.field("frame", pa.int64(), nullable=False),
        pa.field("player_id", pa.string(), nullable=False),
        pa.field("keypoints", pa.list_(pa.list_(pa.float64(), 3), 17), nullable=False),
    ]
)


# ----------------------------------------------------------------------------- events
class RallyState(StrEnum):
    """Spec rally FSM states. Phase 0 ports the upstream FSM, which has no SERVE_READY."""

    IDLE = "IDLE"
    SERVE_READY = "SERVE_READY"
    IN_PLAY = "IN_PLAY"
    DEAD = "DEAD"


class BodyPart(StrEnum):
    """Spec body-part table (COCO keypoint groups). THIGH is in the spec's table but not in
    its 4-class metric; it is kept as its own class (ADR-0025)."""

    FOOT = "foot"
    CHEST = "chest"
    HEAD = "head"
    SHOULDER = "shoulder"
    THIGH = "thigh"


class TouchType(StrEnum):
    SERVE = "serve"
    RECEPTION = "reception"
    DEFENSE = "defense"
    SET = "set"
    ATTACK = "attack"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Touch(_Model):
    frame: int
    player: str = Field(pattern=r"^[AB][12]$")
    type: TouchType
    body_part: BodyPart
    court_xy: tuple[float, float] | None = None  # the touching player's feet (metres)
    ball_landing_xy: tuple[float, float] | None = None
    confidence: float | None = None  # attribution probability of `player`
    # Additive (ADR-0025)
    touch_id: str | None = None  # stable id "<rally>-<index>" for PATCH /touches/{id}
    body_part_low_confidence: bool = False  # two groups within body_part_margin
    shark: bool = False  # shark attack: ankle above head, <= shark_max_net_dist_m from net
    crosses_net: bool = False
    kind: str | None = None  # turn | speed | occluded (how the candidate was found)
    landing_source: str | None = None  # bounce | receiver (next contact position)
    probs: dict[str, float] = Field(default_factory=dict)  # attribution over the 4 slots
    corrected: bool = False  # changed by a user correction (footvision.corrections)


class Rally(_Model):
    rally_id: int
    start_frame: int
    end_frame: int
    serving_team: str | None = Field(default=None, pattern=r"^[AB]$")
    winner_team: str | None = Field(default=None, pattern=r"^[AB]$")
    end_reason: str | None = None
    touches: list[Touch] = Field(default_factory=list)
    # Additive (ADR-0025)
    landing_xy: tuple[float, float] | None = None
    landing_line_dist_m: float | None = None
    uncertain: bool = False  # landing within stats.line_uncertain_m of a line
    fault: str | None = None  # double_touch | too_many_touches (rule violation kept)


class MatchEvents(_Model):
    """`match_events.json`: the single source of truth for stats and insights."""

    video_id: str
    pipeline_version: str
    fps: float
    rallies: list[Rally]
    court_size_m: float | None = None
    low_reliability: bool = False  # video below min fps / height (spec user flow step 1)
