"""`players` stage (Phase 2): RF-DETR person detection + ByteTrack + position re-ID.

Spec "Players" steps 1-5 (`footvision.players.tracking` has the step-by-step logic):
detect people (conf >= `players.det_conf`) every `players.det_every_frames` frames, keep
those whose foot point lies inside the court + `players.court_margin_m`, track, keep the
longest tracks (<= 2 per side), link them into slots A1/A2/B1/B2 by position re-ID, fill
the skipped frames, One-Euro smooth the foot positions, reject > `players.max_speed_mps`.

Outputs (in `outputs/<video>/players/`):
- `players.parquet` (`PLAYERS_SCHEMA`); `keypoints` is left null here, pose runs only
  around touch candidates and lives in `pose.parquet` (ADR-0022).
- `others.parquet`  every detected person who is not one of the four players (bystanders,
  people on neighbouring courts): the clip renderer blurs them (spec privacy rule).
- `players.json`    slot summary, track links and diagnostics.
- `previews/<slot>.jpg` one crop per slot from the first `players.preview_s` seconds, for
  the name-assignment screen (spec user flow step 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from footvision.config import PlayersConfig
from footvision.court import CourtMapper
from footvision.paths import weights_dir
from footvision.pipeline.dag import StageContext
from footvision.players.detect import FrameDetections, RFDETRDetector, detect_video
from footvision.players.tracking import (
    SlotLinks,
    SmoothParams,
    TrackerParams,
    add_court_xy,
    assign_slots,
    bytetrack,
    densify,
    detections_frame,
    select_tracks,
    smooth,
    split_on_court,
)
from footvision.schemas import OTHERS_SCHEMA, PLAYERS_SCHEMA
from footvision.stages.base import BaseStage, write_json
from footvision.stages.common import load_mapper
from footvision.stages.probe import load_probe
from footvision.video import read_frame
from footvision.weights import RFDETR_SOURCES, pinned_path, verified_path

PREVIEW_PAD = 0.15  # crop padding around the bbox, as a fraction of its size


@dataclass
class TrackingResult:
    players: pd.DataFrame  # one row per (frame, player_id)
    others: pd.DataFrame  # frame, x1, y1, x2, y2, conf
    links: SlotLinks
    dropped_tracks: list[int]
    jumps_rejected: int
    n_detections: int


def track_players(
    dets: list[FrameDetections],
    mapper: CourtMapper,
    size_m: float,
    fps: float,
    cfg: PlayersConfig,
) -> TrackingResult:
    """Everything after detection; pure given its inputs (unit-tested with fake boxes)."""
    df = add_court_xy(detections_frame(dets), mapper)
    df["det_id"] = np.arange(len(df), dtype=np.int64)
    on, off = split_on_court(df, size_m, cfg.court_margin_m)
    tracked = bytetrack(
        on,
        TrackerParams(
            det_fps=fps / cfg.det_every_frames,
            lost_s=cfg.track_lost_s,
            activation_conf=cfg.track_activation_conf,
            high_conf=cfg.track_high_conf,
        ),
    )
    kept, dropped = select_tracks(tracked, size_m, cfg.max_per_side, cfg.max_overlap_frac)
    links = assign_slots(
        kept, size_m, fps, cfg.reid_max_gap_s, cfg.reid_max_dist_m, cfg.reid_group_s
    )
    kept = kept[kept["track_id"].isin(list(links.track_slot))].copy()
    kept["player_id"] = kept["track_id"].map(links.track_slot).astype(str)
    kept["team"] = kept["player_id"].str[0]
    kept["reid_uncertain"] = kept["track_id"].map(links.track_uncertain).astype(bool)
    # Bystanders = off-court people + on-court tracks that are not one of the four players.
    # Unconfirmed single detections are not included: they are mostly the players' own
    # first frames, which must not be blurred.
    other_ids = pd.concat(
        [off["det_id"], tracked.loc[~tracked["det_id"].isin(kept["det_id"]), "det_id"]]
    )
    others = df[df["det_id"].isin(other_ids)][["frame", "x1", "y1", "x2", "y2", "conf"]]

    base = kept.drop(columns=["det_id", "foot_x", "foot_y", "cx", "cy"])
    dense = densify(base, round(cfg.interp_max_gap_s * fps))
    dense = add_court_xy(dense, mapper)
    smoothed, rejected = smooth(
        dense,
        SmoothParams(
            fps=fps,
            max_speed_mps=cfg.max_speed_mps,
            max_gap_frames=max(1, round(cfg.interp_max_gap_s * fps)),
            min_cutoff=cfg.one_euro_min_cutoff,
            beta=cfg.one_euro_beta,
            d_cutoff=cfg.one_euro_d_cutoff,
        ),
    )
    return TrackingResult(
        players=smoothed,
        others=others.sort_values("frame").reset_index(drop=True),
        links=links,
        dropped_tracks=dropped,
        jumps_rejected=rejected,
        n_detections=len(df),
    )


def write_players_parquet(df: pd.DataFrame, path: Path) -> Path:
    bbox = df[["x1", "y1", "x2", "y2"]].to_numpy(np.float64).tolist()
    foot = df[["sx", "sy"]].to_numpy(np.float64).tolist()
    table = pa.table(
        {
            "frame": df["frame"].astype("int64"),
            "player_id": df["player_id"].astype(str),
            "team": df["team"].astype(str),
            "bbox": bbox,
            "foot_court_xy": foot,
            "speed": df["speed"].astype("float64"),
            "keypoints": [None] * len(df),
            "track_id": df["track_id"].astype("int64"),
            "conf": df["conf"].astype("float64"),
            "interpolated": df["interpolated"].astype(bool),
            "reid_uncertain": df["reid_uncertain"].astype(bool),
        },
        schema=PLAYERS_SCHEMA,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def read_players_parquet(path: Path) -> pd.DataFrame:
    """Players table with flat columns: x1 y1 x2 y2 (pixels) and cx cy (court metres)."""
    df: pd.DataFrame = pq.read_table(path).to_pandas()
    if df.empty:
        cols = ["x1", "y1", "x2", "y2", "cx", "cy"]
        empty: pd.DataFrame = df.assign(**{c: pd.Series(dtype="float64") for c in cols})
        return empty
    box = np.array(df["bbox"].tolist(), dtype=np.float64).reshape(-1, 4)
    foot = np.array(df["foot_court_xy"].tolist(), dtype=np.float64).reshape(-1, 2)
    out: pd.DataFrame = df.assign(
        x1=box[:, 0], y1=box[:, 1], x2=box[:, 2], y2=box[:, 3], cx=foot[:, 0], cy=foot[:, 1]
    )
    return out


def write_others_parquet(df: pd.DataFrame, path: Path) -> Path:
    table = pa.Table.from_pandas(
        df[["frame", "x1", "y1", "x2", "y2", "conf"]].reset_index(drop=True),
        schema=OTHERS_SCHEMA,
        preserve_index=False,
    )
    pq.write_table(table, path)
    return path


def write_previews(
    video: Path, players: pd.DataFrame, fps: float, preview_s: float, out_dir: Path
) -> dict[str, str]:
    """Best crop (largest, most confident detection) of each slot in the first minute."""
    out: dict[str, str] = {}
    real = players[~players["interpolated"]]
    for slot, rows in real.groupby("player_id"):
        early = rows[rows["frame"] < preview_s * fps]
        pool = early if not early.empty else rows
        score = (pool["conf"] * (pool["y2"] - pool["y1"])).to_numpy(np.float64)
        best = pool.iloc[int(np.argmax(score))]
        frame = read_frame(video, int(best["frame"]))
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (float(best[c]) for c in ("x1", "y1", "x2", "y2"))
        px, py = (x2 - x1) * PREVIEW_PAD, (y2 - y1) * PREVIEW_PAD
        crop = frame[
            max(0, int(y1 - py)) : min(h, int(y2 + py)),
            max(0, int(x1 - px)) : min(w, int(x2 + px)),
        ]
        rel = f"previews/{slot}.jpg"
        (out_dir / "previews").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / rel), crop)
        out[str(slot)] = rel
    return out


def summary(res: TrackingResult, fps: float) -> dict[str, Any]:
    p = res.players
    slots: dict[str, Any] = {}
    for slot, rows in p.groupby("player_id"):
        tids = sorted({int(t) for t in rows["track_id"]})
        slots[str(slot)] = {
            "team": str(slot)[0],
            "track_ids": tids,
            "first_frame": int(rows["frame"].min()),
            "last_frame": int(rows["frame"].max()),
            "frames": len(rows),
            "uncertain_frames": int(rows["reid_uncertain"].sum()),
            "mean_speed_mps": round(float(rows["speed"].mean()), 3),
        }
    return {
        "fps": fps,
        "slots": slots,
        "links": res.links.events,
        "dropped_tracks": res.dropped_tracks,
        "unassigned_tracks": res.links.unassigned,
        "jumps_rejected": res.jumps_rejected,
        "detections": res.n_detections,
        "others": len(res.others),
    }


def detector_weights(cfg: PlayersConfig, verify: bool = True) -> Path:
    """The fine-tuned checkpoint pinned in the config, else the COCO one from the manifest."""
    if cfg.weights_file is None or cfg.weights_sha256 is None:
        path = weights_dir() / RFDETR_SOURCES[cfg.model_size].filename
        return verified_path(path) if verify else path
    path = weights_dir() / cfg.weights_file
    return pinned_path(path, cfg.weights_sha256) if verify else path


class PlayersStage(BaseStage):
    name = "players"
    inputs = ("probe", "court", "motion")
    config_sections = ("players", "court")
    code_version = "1"
    phase = 2

    def external_inputs(self, ctx: StageContext) -> list[Path]:
        return [detector_weights(ctx.config.players, verify=False)]

    def run(self, ctx: StageContext) -> Path:
        from footvision.stages.ball import pick_device

        cfg = ctx.config.players
        probe = load_probe(ctx.inputs["probe"])
        mapper = load_mapper(ctx.inputs["court"], ctx.inputs.get("motion"))
        detector = RFDETRDetector(
            cfg.model_size,
            detector_weights(cfg),
            str(pick_device(ctx.options.get("device"))),
            cfg.det_conf,
            class_name=cfg.class_name,
            fine_tuned=cfg.weights_file is not None,
        )
        dets = detect_video(ctx.video.path, detector, cfg.det_every_frames, cfg.det_batch_size)
        res = track_players(dets, mapper, ctx.config.court.size_m, probe.fps, cfg)
        out = write_players_parquet(res.players, ctx.out_dir / "players.parquet")
        write_others_parquet(res.others, ctx.out_dir / "others.parquet")
        previews = write_previews(
            ctx.video.path, res.players, probe.fps, cfg.preview_s, ctx.out_dir
        )
        write_json(ctx.out_dir / "players.json", {**summary(res, probe.fps), "previews": previews})
        return out
