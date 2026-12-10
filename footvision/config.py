"""Pipeline and court configuration, loaded from YAML into validated Pydantic models.

`configs/pipeline.yaml` holds every algorithm threshold (spec: all thresholds live in one
config, not in code). A court config (e.g. `configs/court/frishman.yaml`) overrides the
`court` and `rules` sections for a specific venue.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from footvision.paths import project_root


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CourtConfig(_Section):
    # Side length of each square half of the court (m). Full court is size_m x 2*size_m.
    size_m: float = Field(ge=8.0, le=9.0)
    net_height_m: float = Field(gt=0.0, le=3.0)
    # Additive (ADR-0020): camera-motion check (spec "Court calibration": ORB every 30
    # frames, median shift above 3 px -> update H and flag the segment).
    motion_check_every_frames: int = Field(default=30, ge=1)
    motion_max_shift_px: float = Field(default=3.0, gt=0.0)


class RulesConfig(_Section):
    max_touches_per_side: int = Field(ge=1)
    no_consecutive_touch: bool


class VideoConfig(_Section):
    min_fps: float = Field(gt=0)
    min_height: int = Field(gt=0)


class BallConfig(_Section):
    model: Path
    heatmap_threshold: float = Field(gt=0.0, lt=1.0)
    max_residual_px: float = Field(gt=0.0)
    max_gap_frames: int = Field(ge=0)
    # Additive (ADR-0020): bounce = downward speed (m/s, image speed over the local pixel
    # scale) that stops or flips at once, at least `bounce_min_player_dist_m` from every
    # player's feet.
    bounce_min_down_speed_mps: float = Field(default=2.0, gt=0.0)
    bounce_min_player_dist_m: float = Field(default=1.0, ge=0.0)
    radius_m: float = Field(default=0.11, gt=0.0)  # ball centre height when on the sand
    bounce_k_frames: int = Field(default=3, ge=1)  # velocity window before/after
    # A "landing" mapped further than this outside the court is an air contact (ADR-0024).
    bounce_max_out_m: float = Field(default=3.0, ge=0.0)
    # Ball pixel within this many bbox heights of a player's box = a touch, not a bounce.
    bounce_bbox_margin: float = Field(default=0.1, ge=0.0)
    bounce_max_after_ratio: float = Field(default=0.25, ge=0.0, lt=1.0)  # "flips at once"
    bounce_nms_s: float = Field(default=0.3, gt=0.0)


class PlayersConfig(_Section):
    det_conf: float = Field(gt=0.0, le=1.0)
    court_margin_m: float = Field(ge=0.0)
    reid_max_gap_s: float = Field(gt=0.0)
    reid_max_dist_m: float = Field(gt=0.0)
    max_speed_mps: float = Field(gt=0.0)
    # Additive (ADR-0020).
    model_size: str = Field(default="medium", pattern=r"^(nano|small|medium|base|large)$")
    det_every_frames: int = Field(default=2, ge=1)  # detect every N frames, interpolate between
    det_batch_size: int = Field(default=8, ge=1)
    track_activation_conf: float = Field(default=0.5, gt=0.0, le=1.0)  # ByteTrack new track
    track_high_conf: float = Field(default=0.6, gt=0.0, le=1.0)  # ByteTrack first association
    track_lost_s: float = Field(default=1.0, gt=0.0)  # ByteTrack lost buffer
    max_per_side: int = Field(default=2, ge=1)  # 2v2: two players each side of the net
    max_overlap_frac: float = Field(default=0.1, ge=0.0, le=1.0)  # extra track tolerated
    reid_group_s: float = Field(default=0.25, gt=0.0)  # tracks starting together: Hungarian
    interp_max_gap_s: float = Field(default=0.5, ge=0.0)  # fill within one track only
    one_euro_min_cutoff: float = Field(default=1.0, gt=0.0)
    one_euro_beta: float = Field(default=0.05, ge=0.0)
    one_euro_d_cutoff: float = Field(default=1.0, gt=0.0)
    preview_s: float = Field(default=60.0, gt=0.0)  # name assignment from the first minute
    # Additive (ADR-0030): fine-tuned checkpoint under weights/, pinned by sha256; None = COCO.
    weights_file: str | None = None
    weights_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    class_name: str = "person"  # class kept from the detector's output

    @model_validator(mode="after")
    def _check_weights(self) -> PlayersConfig:
        if (self.weights_file is None) != (self.weights_sha256 is None):
            raise ValueError("players.weights_file and players.weights_sha256 go together")
        return self


class PoseConfig(_Section):
    # Spec "Performance": pose runs only in +-10 frame windows around touch candidates.
    window_frames: int = Field(default=10, ge=0)
    model: str = Field(default="rtmpose-m", pattern=r"^rtmpose-(s|m|x)$")
    min_bbox_px: int = Field(default=24, ge=1)


class RallyConfig(_Section):
    serve_still_s: float = Field(gt=0.0)
    serve_timeout_s: float = Field(gt=0.0)
    dead_after_lost_s: float = Field(gt=0.0)
    # Additive (ADR-0020): values from the spec's FSM diagram / text, made explicit.
    dead_hold_s: float = Field(default=3.0, ge=0.0)  # DEAD -> IDLE "after 3 s"
    still_max_speed_mps: float = Field(default=0.5, gt=0.0)  # "ball still"
    serve_kick_min_speed_mps: float = Field(default=4.0, gt=0.0)  # "speed spike"
    serve_zone_m: float = Field(default=2.5, gt=0.0)  # ball rests within this of a baseline
    net_stop_dist_m: float = Field(default=1.0, gt=0.0)  # "ball stopped near the net"
    # Start a rally on sustained flight when no SERVE_READY was seen (ball hidden by the
    # server). 0 disables: between points players kick the ball back to the server, and
    # those passes must not become rallies (ADR-0024).
    fallback_min_flight_s: float = Field(default=0.0, ge=0.0)
    team_side_window_s: float = Field(default=0.5, gt=0.0)  # players looked at for sides


class TouchesConfig(_Section):
    k_frames: int = Field(ge=1)
    min_turn_deg: float = Field(gt=0.0, lt=180.0)
    speed_ratio_range: tuple[float, float]
    max_dist_bbox_ratio: float = Field(gt=0.0)
    nms_window: int = Field(ge=1)
    attribution_window: int = Field(ge=1)
    # Additive (ADR-0020): values from the spec text, made explicit.
    occlusion_max_gap_frames: int = Field(default=12, ge=1)  # touch hidden by a body
    body_part_margin: float = Field(default=0.15, ge=0.0, lt=1.0)  # "less than 15% apart"
    shark_max_net_dist_m: float = Field(default=2.0, gt=0.0)
    # A rule-violating attribution (double touch) is kept only if its posterior beats the
    # best legal sequence with at least this probability; it then ends the rally as a fault.
    violation_min_prob: float = Field(default=0.9, gt=0.0, le=1.0)
    # s_p = sum c / (d + eps) with d in body heights (bbox height), see ADR-0025.
    attribution_eps: float = Field(default=0.05, gt=0.0)
    min_ball_speed_px_s: float = Field(default=120.0, ge=0.0)  # @1080p, ignore a still ball
    candidate_bbox_margin: float = Field(default=0.5, ge=0.0)  # pre-pose proximity (x bbox h)
    keypoint_min_conf: float = Field(default=0.3, ge=0.0, le=1.0)
    foot_extension: float = Field(default=0.15, ge=0.0)  # ankle extended along the shank
    body_part_frames: int = Field(default=2, ge=0)  # nearest pose within +-N frames

    @model_validator(mode="after")
    def _check_ratio_range(self) -> TouchesConfig:
        lo, hi = self.speed_ratio_range
        if not 0.0 < lo < hi:
            raise ValueError(f"speed_ratio_range must satisfy 0 < lo < hi, got {lo}, {hi}")
        return self


class TrainingConfig(_Section):
    """Phase 1 data tooling (hard examples, dataset builder)."""

    hard_window_s: float = Field(default=4.0, gt=0.0)  # length of a clip to annotate
    hard_low_conf: float = Field(default=0.5, ge=0.0, le=1.0)  # detections below are "hard"
    hard_min_score: float = Field(default=0.25, ge=0.0, le=1.0)  # share of hard frames
    hard_max_clips: int = Field(default=20, ge=1)
    min_visible_frames: int = Field(default=10, ge=0)  # skip clips with fewer labelled balls
    # third-party COCO exports (train inspect-coco / eval coco-ball)
    coco_thumb_px: int = Field(default=48, ge=8)  # thumbnail side for pixel comparisons
    coco_copy_box_tol_px: float = Field(default=1.5, ge=0.0)  # augmented copies: box rounding
    coco_copy_min_corr: float = Field(default=0.93, ge=0.0, le=1.0)  # exposure/grayscale copies
    coco_twin_min_corr: float = Field(default=0.995, ge=0.0, le=1.0)  # near-identical frames
    coco_twin_box_tol_px: float = Field(default=3.0, ge=0.0)
    coco_seq_min_corr: float = Field(default=0.95, ge=0.0, le=1.0)  # frame n -> n+1, same shot


class StatsConfig(_Section):
    line_uncertain_m: float = Field(default=0.30, ge=0.0)  # spec: within 30 cm of a line
    heatmap_cell_m: float = Field(default=0.5, gt=0.0)


class InsightsConfig(_Section):
    min_insights: int = Field(default=3, ge=0)
    max_insights: int = Field(default=5, ge=1)
    use_llm: bool = True  # False: template wording only (no network)
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = Field(default="low", pattern=r"^(low|medium|high|xhigh|max)$")
    language: str = Field(default="he", pattern=r"^(he|en)$")
    clip_pad_s: float = Field(default=1.0, ge=0.0)
    max_clips_per_insight: int = Field(default=3, ge=0)
    clips: bool = True  # cut and blur clips with FFmpeg
    # Rule thresholds (spec "Insights" table; values are starting points for tuning)
    min_events: int = Field(default=3, ge=1)  # fewest events a rule may generalise from
    coverage_gap_min_share: float = Field(default=0.4, gt=0.0, le=1.0)
    coverage_gap_min_partner_dist_m: float = Field(default=1.0, ge=0.0)
    reception_min_ratio: float = Field(default=1.5, gt=1.0)
    serve_deep_m: float = Field(default=2.0, gt=0.0)  # landing within this of the baseline
    serve_min_diff: float = Field(default=0.2, gt=0.0, le=1.0)
    defense_min_diff_m: float = Field(default=1.0, gt=0.0)
    attack_min_share: float = Field(default=0.5, gt=0.0, le=1.0)


class BroadcastConfig(_Section):
    """TV-broadcast input (ADR-0032): scoreboard reading and replay-transition detection."""

    sample_fps: float = Field(default=5.0, gt=0.0)  # frames read per second of video
    thumb_width: int = Field(default=160, ge=32)  # transition detection works on thumbnails
    logo_min_corr: float = Field(default=0.6, ge=-1.0, le=1.0)  # scoreboard on screen
    ocr_min_conf: float = Field(default=0.5, ge=0.0, le=1.0)
    ocr_scale: float = Field(default=3.0, gt=0.0)  # digits are upscaled before OCR
    crop_change: float = Field(default=4.0, ge=0.0)  # mean grey change that triggers a re-read
    min_state_s: float = Field(default=1.6, ge=0.0)  # a score must stay this long to count
    state_gap_s: float = Field(default=10.0, ge=0.0)  # unreadable gap inside one state
    set_reset_min_total: int = Field(default=6, ge=1)  # points before a reset means a new set
    wipe_flat_std: float = Field(default=3.0, ge=0.0)  # grey std (5x5) of a flat graphic pixel
    wipe_colour_tol: float = Field(default=25.0, ge=0.0)  # BGR distance to a wipe colour
    wipe_min_frac: float = Field(default=0.25, gt=0.0, le=1.0)  # share of wipe pixels
    wipe_gap_frames: int = Field(default=3, ge=0)  # merge wipe frames this close
    wipe_colours: int = Field(default=3, ge=1)  # k-means clusters on the example frames
    wipe_min_colour_share: float = Field(default=0.1, ge=0.0, le=1.0)
    replay_max_s: float = Field(default=15.0, gt=0.0)  # longer footage between wipes is live
    rally_check_min_s: float = Field(default=3.0, ge=0.0)  # shorter rally windows are flagged
    rally_check_max_s: float = Field(default=90.0, gt=0.0)  # and so are longer ones
    missed_point_penalty_s: float = Field(default=20.0, ge=0.0)  # score-chain cost of a jump
    # Digit templates (ADR-0034)
    digit_boot_conf: float = Field(default=0.9, ge=0.0, le=1.0)  # OCR reads that become templates
    digit_min_corr: float = Field(default=0.8, ge=-1.0, le=1.0)  # weaker best match = unreadable
    digit_k: int = Field(default=5, ge=1)  # nearest templates that vote
    digit_min_height: float = Field(default=0.3, gt=0.0, le=1.0)  # share of the crop height
    digit_max_height: float = Field(default=0.9, gt=0.0, le=1.0)
    digit_max_width: float = Field(default=0.6, gt=0.0, le=1.0)  # share of the crop width
    overlay_red_min: int = Field(default=140, ge=0, le=255)  # red overlay drawn over the board
    overlay_red_margin: int = Field(default=60, ge=0, le=255)
    # Main-camera shots (ADR-0036)
    shot_fps: float = Field(default=1.0, gt=0.0)  # frames classified per second
    shot_size: tuple[int, int] = (320, 180)  # frame size for the classifier (width, height)
    shot_threshold: float = Field(default=0.5, ge=0.0, le=1.0)  # P(main camera) above = main
    shot_l2: float = Field(default=1e-3, ge=0.0)  # logistic-regression weight penalty
    shot_iters: int = Field(default=200, ge=1)  # L-BFGS iterations
    shot_cv_folds: int = Field(default=5, ge=2)  # contiguous blocks for the label check
    shot_max_gap_s: int = Field(default=2, ge=0)  # bridge shorter non-main gaps in a stretch
    shot_min_s: int = Field(default=3, ge=1)  # shorter live stretches are dropped
    # Detections on live footage (ADR-0037)
    detect_fps: float = Field(default=10.0, gt=0.0)
    detect_player_conf: float = Field(default=0.3, gt=0.0, le=1.0)
    detect_ball_conf: float = Field(default=0.1, gt=0.0, le=1.0)
    detect_batch: int = Field(default=8, ge=1)
    detect_top_players: int = Field(default=12, ge=1)  # boxes kept per frame
    detect_top_balls: int = Field(default=5, ge=1)
    ball_weights_file: str = "ball_ft/rfdetr-medium-ball.pth"  # under weights/, ADR-0035
    ball_weights_sha256: str = Field(
        default="125b7117c9d6f527e0d69a372c6308c8b5626c98e7843d72a6e1bc438d248dcf",
        pattern=r"^[0-9a-f]{64}$",
    )
    # Panorama registration of the main camera (ADR-0038)
    pano_ref_s: int | None = Field(default=None, ge=0)  # reference second; None = first live
    pano_features: int = Field(default=2500, ge=100)  # SIFT features per registered second
    pano_frame_features: int = Field(default=1500, ge=100)  # per detection frame
    pano_ratio: float = Field(default=0.75, gt=0.0, lt=1.0)  # Lowe ratio test
    pano_ransac_px: float = Field(default=3.0, gt=0.0)
    pano_min_inliers: int = Field(default=40, ge=8)  # second to second
    pano_frame_min_inliers: int = Field(default=30, ge=8)  # frame to second / previous frame
    pano_keyframes: int = Field(default=40, ge=0)  # recent keyframes tried when chaining fails
    pano_workers: int = Field(default=6, ge=1)  # processes registering points' frames
    # Attacks from detections on the court (ADR-0039)
    court_half_m: float = Field(default=9.0, gt=0.0)  # half-court length assumed in metres
    ball_min_conf: float = Field(default=0.15, ge=0.0, le=1.0)
    ball_size_px: tuple[float, float] = (8.0, 90.0)  # ball box side range, detection pixels
    ball_static_px: float = Field(default=6.0, ge=0.0)  # same image spot ...
    ball_static_share: float = Field(default=0.25, gt=0.0, le=1.0)  # ... in this share of frames
    ball_static_ref_px: float = Field(default=5.0, ge=0.0)  # same panorama spot ...
    ball_static_ref_n: int = Field(default=3, ge=1)  # ... in this many other frames ...
    ball_static_ref_dt_s: float = Field(default=0.5, ge=0.0)  # ... further apart than this
    ball_max_speed_px: float = Field(default=2500.0, gt=0.0)  # image px/s between frames
    ball_miss_cost: float = Field(default=2.5, ge=0.0)  # Viterbi cost of a frame without ball
    player_min_conf: float = Field(default=0.5, ge=0.0, le=1.0)
    player_court_x: float = Field(default=1.3, gt=0.0)  # feet beyond |x| are not players
    player_court_y: tuple[float, float] = (-0.25, 1.3)
    referee_box: tuple[float, float] = (0.25, 0.02)  # |x| below and y below = the referee
    attack_max_m: float = Field(default=1.5, gt=0.0)  # sent from this close to the net = attack
    attack_near_m: float = Field(default=0.5, ge=0.0)  # flagged when this close to that limit
    serve_min_x: float = Field(default=0.85, gt=0.0)  # first crossing sent from beyond = serve
    touch_max: float = Field(default=0.35, gt=0.0)  # ball to box, in box heights
    touch_before_s: float = Field(default=1.0, gt=0.0)  # sender looked for before a crossing
    deep_from: float = Field(default=0.5, gt=0.0, lt=1.0)  # share of the half-court
    out_tol: float = Field(default=0.03, ge=0.0)  # landing tolerance outside the lines
    side_vote_ratio: float = Field(default=2.0, ge=1.0)  # team side is sure with this majority
    side_vote_min: int = Field(default=3, ge=1)  # and this many votes


class PipelineConfig(_Section):
    court: CourtConfig
    rules: RulesConfig
    video: VideoConfig
    ball: BallConfig
    players: PlayersConfig
    pose: PoseConfig = PoseConfig()
    rally: RallyConfig
    touches: TouchesConfig
    training: TrainingConfig = TrainingConfig()
    stats: StatsConfig = StatsConfig()
    insights: InsightsConfig = InsightsConfig()
    broadcast: BroadcastConfig = BroadcastConfig()

    def section(self, name: str) -> dict[str, Any]:
        """JSON-serialisable dict of one section (used for cache keys)."""
        value = getattr(self, name)
        if not isinstance(value, BaseModel):
            raise KeyError(f"unknown config section: {name}")
        dumped: dict[str, Any] = value.model_dump(mode="json")
        return dumped

    def canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


class CourtFile(_Section):
    """A venue config: overrides `court` and `rules` of the pipeline config."""

    name: str
    location: str = ""
    court: CourtConfig
    rules: RulesConfig | None = None


Box = tuple[int, int, int, int]  # x1 y1 x2 y2, pixels of the full-resolution frame


class ScoreboardLayout(_Section):
    logo: Box  # a part of the scoreboard that never changes (visibility check)
    points: tuple[Box, Box]  # team shown on top, team below
    sets: tuple[Box, Box] | None = None
    sets_light_on_dark: bool = True  # sets digits are inverted before OCR


class BroadcastFile(_Section):
    """One broadcast's screen layout (`configs/broadcast/*.yaml`), set up once per source."""

    name: str
    frame_size: tuple[int, int] = (1920, 1080)  # width, height the boxes refer to
    reference_s: float = Field(ge=0.0)  # a moment with the scoreboard fully visible
    scoreboard: ScoreboardLayout
    masks: list[Box] = []  # overlays ignored by every detector (webcam box, logos)
    wipe_examples_s: list[float] = Field(min_length=1)  # moments showing the replay transition


DEFAULT_PIPELINE_CONFIG = Path("configs/pipeline.yaml")


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return data


def resolve(path: Path) -> Path:
    """Resolve a repo-relative path against the project root."""
    return path if path.is_absolute() else project_root() / path


def load_court_file(path: Path) -> CourtFile:
    return CourtFile.model_validate(_read_yaml(resolve(path)))


def load_broadcast_file(path: Path) -> BroadcastFile:
    return BroadcastFile.model_validate(_read_yaml(resolve(path)))


def load_pipeline_config(
    path: Path | None = None, court_config: Path | None = None
) -> PipelineConfig:
    """Load `configs/pipeline.yaml` (or `path`), optionally overridden by a court config."""
    raw = _read_yaml(resolve(path or DEFAULT_PIPELINE_CONFIG))
    if court_config is not None:
        court = load_court_file(court_config)
        raw["court"] = court.court.model_dump(mode="json")
        if court.rules is not None:
            raw["rules"] = court.rules.model_dump(mode="json")
    return PipelineConfig.model_validate(raw)
