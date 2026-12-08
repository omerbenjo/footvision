"""`pose` stage (Phase 3): RTMPose keypoints around touch candidates only (ADR-0022).

Spec "Performance": pose runs only in +-`pose.window_frames` windows around candidates, on
every player present in those frames whose bbox is at least `pose.min_bbox_px` tall.
Output `pose.parquet` (`POSE_SCHEMA`): frame, player_id, keypoints[17][3] in pixels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from footvision.paths import weights_dir
from footvision.pipeline.dag import StageContext
from footvision.players.pose import PoseEstimator, RTMPoseEstimator
from footvision.schemas import POSE_SCHEMA
from footvision.stages.base import BaseStage, read_json, write_json
from footvision.stages.players import read_players_parquet
from footvision.video import iter_selected_frames
from footvision.weights import RTMPOSE_SOURCES, verified_path


def pose_frames(clusters: list[list[int]], window: int, n_frames: int) -> list[int]:
    frames: set[int] = set()
    for a, b in clusters:
        frames.update(range(max(0, a - window), min(n_frames - 1, b + window) + 1))
    return sorted(frames)


def run_pose(
    video: Path,
    players: pd.DataFrame,
    frames: list[int],
    estimator: PoseEstimator,
    min_bbox_px: int,
) -> pd.DataFrame:
    wanted = set(frames)
    by_frame: dict[int, pd.DataFrame] = {
        int(g["frame"].iloc[0]): g
        for _, g in players[players["frame"].isin(wanted)].groupby("frame")
    }
    rows: list[tuple[int, str, list[list[float]]]] = []
    for f, image in iter_selected_frames(video, [f for f in frames if f in by_frame]):
        g = by_frame[f]
        g = g[(g["y2"] - g["y1"]) >= min_bbox_px]
        if g.empty:
            continue
        kps = estimator(image, g[["x1", "y1", "x2", "y2"]].to_numpy(np.float64).tolist())
        for pid, kp in zip(g["player_id"], kps, strict=True):
            rows.append((f, str(pid), np.asarray(kp, dtype=np.float64).tolist()))
    return pd.DataFrame(rows, columns=["frame", "player_id", "keypoints"])


def write_pose_parquet(df: pd.DataFrame, path: Path) -> Path:
    table = pa.Table.from_pandas(df, schema=POSE_SCHEMA, preserve_index=False)
    pq.write_table(table, path)
    return path


def read_pose_index(path: Path) -> dict[tuple[int, str], np.ndarray]:
    df = pq.read_table(path).to_pandas()
    return {
        (int(f), str(p)): np.array(k.tolist(), dtype=np.float64).reshape(17, 3)
        for f, p, k in zip(df["frame"], df["player_id"], df["keypoints"], strict=True)
    }


class PoseStage(BaseStage):
    name = "pose"
    inputs = ("probe", "players", "candidates")
    config_sections = ("pose",)
    code_version = "1"
    phase = 3

    def external_inputs(self, ctx: StageContext) -> list[Path]:
        return [weights_dir() / RTMPOSE_SOURCES[ctx.config.pose.model].filename]

    def run(self, ctx: StageContext) -> Path:
        from footvision.stages.probe import load_probe

        cfg = ctx.config.pose
        probe = load_probe(ctx.inputs["probe"])
        players = read_players_parquet(ctx.inputs["players"])
        meta = read_json(ctx.inputs["candidates"].with_name("candidates.json"))
        frames = pose_frames(meta["clusters"], cfg.window_frames, probe.n_frames)
        weights = verified_path(weights_dir() / RTMPOSE_SOURCES[cfg.model].filename)
        df = run_pose(
            ctx.video.path, players, frames, RTMPoseEstimator(cfg.model, weights), cfg.min_bbox_px
        )
        out = write_pose_parquet(df, ctx.out_dir / "pose.parquet")
        write_json(
            ctx.out_dir / "pose.json",
            {"frames": len(frames), "poses": len(df), "model": cfg.model},
        )
        return out
