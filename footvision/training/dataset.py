"""Training-set builder: annotated videos/clips -> the TrackNet training layout used by the
upstream fine-tune script (`<out>/train/<name>/{csv,frame}/<rally_id>`, per-rally and
match-level `median.npz`).

Input is a YAML spec (`training/sets/<name>.yaml`):

    name: footvolley_v1
    videos:
      - video: data/hard_examples/x/clips/x_0001234.mp4
        ball: data/hard_examples/x/clips/x_0001234_ball.csv
        ball_visibility: tracknet      # or bvv (upstream tool: 2 = not visible, 0 = unlabeled)

Every video passes the test-set guard before anything is written. `dataset.json` records
each video's fingerprint so the fine-tune launcher can re-check the guard.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from footvision.config import TrainingConfig
from footvision.evaluation.ball import VisibilityScheme, load_tracknet_csv
from footvision.evaluation.manifest import EvalManifest, resolve_relative
from footvision.training.guard import check_training_video, test_fingerprints

TRACKNET_W, TRACKNET_H = 512, 288


class TrainingVideo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    video: Path
    ball: Path
    ball_visibility: VisibilityScheme = "tracknet"


class TrainingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    videos: list[TrainingVideo]


def load_spec(path: Path) -> TrainingSpec:
    return TrainingSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def dense_labels(gt: pd.DataFrame, n_frames: int) -> tuple[pd.DataFrame, int]:
    """One row per frame 0..n-1 (the trainer pairs rows with frame files by position).
    Frames with no label become not-visible, as upstream does; their count is returned."""
    gt = gt[(gt["frame"] >= 0) & (gt["frame"] < n_frames)].drop_duplicates("frame")
    df = pd.DataFrame({"Frame": np.arange(n_frames, dtype=np.int64)})
    df = df.merge(
        gt.rename(columns={"frame": "Frame"}), on="Frame", how="left", validate="one_to_one"
    )
    unlabeled = int(df["visible"].isna().sum())
    vis = df["visible"].astype("boolean").fillna(False).astype(bool)
    return (
        pd.DataFrame(
            {
                "Frame": df["Frame"],
                "Visibility": vis.astype(int),
                "X": np.where(vis, df["x"].fillna(0).round(), 0).astype(int),
                "Y": np.where(vis, df["y"].fillna(0).round(), 0).astype(int),
            }
        ),
        unlabeled,
    )


def frame_count(video: Path) -> int:
    """Decoded frame count (exact; matches the extracted PNGs)."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe not found on PATH")
    r = subprocess.run(
        [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return int(r.stdout.strip())


def extract_png_frames(video: Path, out_dir: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH")
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(video), "-fps_mode", "passthrough",
         "-start_number", "0", str(out_dir / "%d.png")],
        check=True,
    )  # fmt: skip


def video_median(video: Path, n_samples: int = 100) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in np.linspace(0, max(total - 1, 0), min(max(total, 1), n_samples), dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    if not frames:
        return np.zeros((TRACKNET_H, TRACKNET_W, 3), dtype=np.uint8)
    return np.asarray(np.median(np.array(frames), axis=0), dtype=np.uint8)


def build_dataset(
    spec: TrainingSpec,
    out_dir: Path,
    manifest: EvalManifest,
    base: Path,
    cfg: TrainingConfig,
    extract_frames: bool = True,
) -> dict[str, Any]:
    test_fps = test_fingerprints(manifest, base)
    checked = []
    for v in spec.videos:  # guard everything before writing anything
        video = resolve_relative(base, v.video)
        checked.append((v, video, check_training_video(video, manifest, base, test_fps)))
    root = out_dir / "train" / spec.name
    csv_dir, frame_base = root / "csv", root / "frame"
    csv_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    medians: list[np.ndarray] = []
    for v, video, fp in checked:
        gt = load_tracknet_csv(resolve_relative(base, v.ball), v.ball_visibility)
        visible = int(gt["visible"].sum())
        if visible < cfg.min_visible_frames:
            entries.append({"video": str(video), "skipped": f"only {visible} visible frames"})
            continue
        rally_id = f"1_{len(medians) + 1:02d}_00"
        n = frame_count(video)
        labels, unlabeled = dense_labels(gt, n)
        labels.to_csv(csv_dir / f"{rally_id}_ball.csv", index=False)
        if extract_frames:
            extract_png_frames(video, frame_base / rally_id)
        median = video_median(video)
        (frame_base / rally_id).mkdir(parents=True, exist_ok=True)
        np.savez(frame_base / rally_id / "median.npz", median=median)
        medians.append(cv2.resize(median, (TRACKNET_W, TRACKNET_H)))
        entries.append({
            "rally_id": rally_id, "video": str(video), "fingerprint": fp, "frames": n,
            "visible": visible, "unlabeled_as_not_visible": unlabeled,
        })  # fmt: skip
    if medians:
        np.savez(root / "median.npz", median=np.median(np.array(medians), axis=0).astype(np.uint8))
    meta = {
        "name": spec.name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "videos": entries,
    }
    (out_dir / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta
