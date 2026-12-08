"""`ball` stage: TrackNetV3 inference + Kalman outlier rejection -> `ball.parquet`.

Spec steps (Ball tracking):
1. TrackNetV3 on consecutive frames at 288x512 with an estimated (median) background.
   The window length comes from the checkpoint (`seq_len`, 8 for the upstream weights).
2. Heatmap -> point: threshold at `ball.heatmap_threshold`, centre of mass of the largest blob;
   no blob -> not visible.
3. Outliers: gravity Kalman filter (upstream `BallTracker`) rejects points whose residual
   exceeds `ball.max_residual_px` (pixels at 1080p, scaled with resolution).
4. Gap fill: parabola over gaps <= `ball.max_gap_frames` (upstream has none).
5. Bounce detection needs player feet, so it runs in the `bounces` stage, which writes the
   complete spec `ball.parquet` (is_bounce, court_x, court_y).

Upstream pieces reused unchanged: the TrackNet network, `compute_median_bg` and the Kalman
`BallTracker`. Upstream's inference `build_batch_tensor` is NOT reused: it appends the median
background after the frames, while both training paths (TrackNetV3 `dataset.py` and upstream
`fast_dataset.py`) put it first. We feed the training layout (DECISIONS.md ADR-0008).
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from numpy.typing import NDArray

from footvision import vendor
from footvision.config import resolve
from footvision.pipeline.dag import StageContext
from footvision.schemas import BALL_SCHEMA
from footvision.stages.base import BaseStage, write_json
from footvision.stages.probe import load_probe
from footvision.video import iter_frames
from footvision.weights import sha256_file, verified_path

log = logging.getLogger(__name__)

NET_W, NET_H = 512, 288
REF_HEIGHT = 1080  # pixel thresholds in the spec/config are expressed at 1080p
# Upstream Kalman defaults (tuned on 30 fps 1080p footage); gravity is rescaled per video.
KALMAN_PROCESS_NOISE = 8.0
KALMAN_MEASUREMENT_NOISE = 4.0
KALMAN_GRAVITY_30FPS_1080P = 0.5  # px / frame^2
KALMAN_REJECTS_TO_BREAK = 3

FloatArray = NDArray[np.float64]


# ----------------------------------------------------------------------------- device / model
def pick_device(requested: str | None = None) -> torch.device:
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class LoadedModel:
    net: torch.nn.Module
    seq_len: int
    bg_mode: str
    device: torch.device


def load_tracknet(weights: Path, device: torch.device) -> LoadedModel:
    """Load a TrackNet checkpoint safely (`weights_only=True`: no pickle code execution)."""
    ckpt: dict[str, Any] = torch.load(str(weights), map_location="cpu", weights_only=True)
    params = ckpt["param_dict"]
    seq_len, bg_mode = int(params["seq_len"]), str(params["bg_mode"])
    in_dim = {
        "concat": (seq_len + 1) * 3,
        "subtract": seq_len,
        "subtract_concat": seq_len * 4,
    }.get(bg_mode, seq_len * 3)
    if bg_mode != "concat":
        raise ValueError(f"unsupported bg_mode {bg_mode!r}: only 'concat' is wired up")
    net: torch.nn.Module = vendor.tracknet_model().TrackNet(in_dim, seq_len)
    net.load_state_dict(ckpt["model"])
    net.to(device).eval()
    return LoadedModel(net=net, seq_len=seq_len, bg_mode=bg_mode, device=device)


# ----------------------------------------------------------------------------- inference
def build_batch(
    sequences: list[NDArray[np.float32]], median: NDArray[np.float32], bg_mode: str
) -> torch.Tensor:
    """(N, C, H, W) input matching training: [median, f_1 .. f_L] RGB in [0, 1] for `concat`."""
    if bg_mode != "concat":
        raise ValueError(f"unsupported bg_mode {bg_mode!r}")
    batch = [
        np.concatenate([median[np.newaxis], seq], axis=0)
        .transpose(0, 3, 1, 2)
        .reshape(-1, NET_H, NET_W)
        for seq in sequences
    ]
    return torch.from_numpy(np.ascontiguousarray(np.stack(batch), dtype=np.float32))


def _prep(frame: NDArray[np.uint8]) -> NDArray[np.float32]:
    rgb = cv2.resize(frame[:, :, ::-1], (NET_W, NET_H))
    return np.asarray(rgb, dtype=np.float32) / 255.0


def predict_heatmaps(
    video: Path,
    model: LoadedModel,
    median: NDArray[np.float32],
    batch_size: int = 8,
) -> Iterator[tuple[int, NDArray[np.float32]]]:
    """Yield (frame_index, heatmap) for every frame, using non-overlapping windows.

    The last partial window is completed with the preceding frames so every frame gets
    exactly one heatmap (upstream drops the tail).
    """
    seq_len = model.seq_len
    recent: deque[NDArray[np.float32]] = deque(maxlen=seq_len)
    window: list[NDArray[np.float32]] = []
    batch: list[tuple[NDArray[np.float32], int, int]] = []  # (seq, first frame, n to emit)

    def flush() -> Iterator[tuple[int, NDArray[np.float32]]]:
        if not batch:
            return
        tensor = build_batch([b[0] for b in batch], median, model.bg_mode).to(model.device)
        with torch.no_grad():
            out = model.net(tensor).float().cpu().numpy()
        for (_, first, n_emit), heat in zip(batch, out, strict=True):
            for k in range(seq_len - n_emit, seq_len):
                yield first + k, heat[k]
        batch.clear()

    n = 0
    for frame in iter_frames(video):
        small = _prep(frame)
        recent.append(small)
        window.append(small)
        n += 1
        if len(window) == seq_len:
            batch.append((np.stack(window), n - seq_len, seq_len))
            window = []
            if len(batch) == batch_size:
                yield from flush()
    if window:
        tail = len(window)
        ctx = list(recent)
        while len(ctx) < seq_len:  # video shorter than one window: pad in front
            ctx.insert(0, ctx[0])
        # The window ends at the last frame, so it starts at n - seq_len (may be negative
        # for padded short videos; only the last `tail` positions are emitted).
        batch.append((np.stack(ctx), n - seq_len, tail))
    yield from flush()


def heatmap_to_point(
    heatmap: NDArray[np.float32], threshold: float, scale: tuple[float, float]
) -> tuple[float, float, float] | None:
    """Centre of mass of the largest blob above `threshold`, in video pixels, + peak value."""
    mask = (heatmap > threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(labels == largest)
    w = heatmap[ys, xs].astype(np.float64)
    cx = float((xs * w).sum() / w.sum())
    cy = float((ys * w).sum() / w.sum())
    # Pixel centres: heatmap pixel i covers [i, i+1) in net space.
    return (cx + 0.5) * scale[0], (cy + 0.5) * scale[1], float(w.max())


# ----------------------------------------------------------------------------- post-processing
@dataclass
class FilteredTrack:
    visible: NDArray[np.bool_]
    x: FloatArray
    y: FloatArray
    vx: FloatArray  # px / s
    vy: FloatArray
    outlier: NDArray[np.bool_]
    interpolated: NDArray[np.bool_] | None = None  # filled by `fill_gaps`


def kalman_filter(
    x: FloatArray,
    y: FloatArray,
    fps: float,
    height: int,
    max_residual_px: float,
    max_gap_frames: int,
) -> FilteredTrack:
    """Reject detections whose distance to the Kalman prediction exceeds the residual limit.

    Same track logic as upstream `suppress_outliers` (accept while the track is being
    established, break after 3 consecutive rejections) but with the spec's pixel-residual
    gate instead of upstream's Mahalanobis gate, and a reset after gaps longer than
    `max_gap_frames` so a stale prediction cannot reject the ball when it reappears.
    """
    tracker_cls = vendor.ball_postprocess().BallTracker
    res_scale = height / REF_HEIGHT
    gravity = KALMAN_GRAVITY_30FPS_1080P * (30.0 / fps) ** 2 * res_scale
    limit = max_residual_px * res_scale
    tracker = tracker_cls(
        process_noise=KALMAN_PROCESS_NOISE,
        measurement_noise=KALMAN_MEASUREMENT_NOISE,
        gravity_py_per_frame=gravity,
    )
    n = len(x)
    out = FilteredTrack(
        visible=np.zeros(n, dtype=bool),
        x=np.full(n, np.nan),
        y=np.full(n, np.nan),
        vx=np.full(n, np.nan),
        vy=np.full(n, np.nan),
        outlier=np.zeros(n, dtype=bool),
    )
    rejects = 0
    since_update = 0
    for i in range(n):
        if tracker.initialized:
            tracker.predict()
            since_update += 1
            if since_update > max_gap_frames + 1:
                tracker.reset()
                rejects = 0
        if math.isnan(x[i]):
            continue
        if tracker.initialized and tracker.established:
            residual = math.hypot(x[i] - tracker.x[0], y[i] - tracker.x[1])
            if residual > limit:
                out.outlier[i] = True
                rejects += 1
                if rejects >= KALMAN_REJECTS_TO_BREAK:
                    tracker.reset()
                    rejects = 0
                continue
        tracker.update(float(x[i]), float(y[i]))
        rejects = 0
        since_update = 0
        out.visible[i] = True
        out.x[i], out.y[i] = x[i], y[i]
        out.vx[i], out.vy[i] = tracker.x[2] * fps, tracker.x[3] * fps
    return out


GAP_CONTEXT_POINTS = 4  # visible points used on each side of a gap for the parabola


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """[start, end) runs where mask is True."""
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(padded)
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def fill_gaps(track: FilteredTrack, max_gap_frames: int, fps: float) -> FilteredTrack:
    """Spec Ball tracking step 4: a gap of at most `max_gap_frames` frames between visible
    points is filled with a parabola (x(t), y(t) quadratic) fitted to up to 4 points on each
    side. Longer gaps stay not visible. Filled frames are flagged `interpolated`."""
    vis = track.visible.copy()
    x, y, vx, vy = track.x.copy(), track.y.copy(), track.vx.copy(), track.vy.copy()
    interp = np.zeros(len(vis), dtype=bool)
    for a, b in _runs(~track.visible):
        if a == 0 or b == len(vis) or b - a > max_gap_frames:
            continue  # leading/trailing gaps have only one side
        before = np.flatnonzero(track.visible[max(0, a - 2 * max_gap_frames) : a])
        after = np.flatnonzero(track.visible[b : b + 2 * max_gap_frames])
        t = np.concatenate(
            [
                (max(0, a - 2 * max_gap_frames) + before)[-GAP_CONTEXT_POINTS:],
                (b + after)[:GAP_CONTEXT_POINTS],
            ]
        )
        if len(t) < 2:
            continue
        deg = min(2, len(t) - 1)
        px = np.polyfit(t, track.x[t], deg)
        py = np.polyfit(t, track.y[t], deg)
        gap = np.arange(a, b)
        x[gap], y[gap] = np.polyval(px, gap), np.polyval(py, gap)
        vx[gap] = np.polyval(np.polyder(px), gap) * fps
        vy[gap] = np.polyval(np.polyder(py), gap) * fps
        vis[gap] = True
        interp[gap] = True
    return FilteredTrack(vis, x, y, vx, vy, track.outlier, interp)


def build_frame(raw_conf: FloatArray, track: FilteredTrack) -> pd.DataFrame:
    n = len(raw_conf)
    return pd.DataFrame(
        {
            "frame": np.arange(n, dtype=np.int64),
            "visible": track.visible,
            "x_px": track.x,
            "y_px": track.y,
            "vx": track.vx,
            "vy": track.vy,
            "is_bounce": np.zeros(n, dtype=bool),
            "court_x": np.full(n, np.nan),
            "court_y": np.full(n, np.nan),
            "conf": raw_conf,
            "outlier": track.outlier,
            "interpolated": (
                track.interpolated if track.interpolated is not None else np.zeros(n, dtype=bool)
            ),
        }
    )


def write_ball_parquet(df: pd.DataFrame, path: Path) -> Path:
    table = pa.Table.from_pandas(df, schema=BALL_SCHEMA, preserve_index=False)
    pq.write_table(table, path)
    return path


def read_ball_parquet(path: Path) -> pd.DataFrame:
    df: pd.DataFrame = pq.read_table(path).to_pandas()
    return df


# ----------------------------------------------------------------------------- stage
class BallStage(BaseStage):
    name = "ball"
    inputs = ("probe",)
    config_sections = ("ball",)
    code_version = "2"

    def run(self, ctx: StageContext) -> Path:
        cfg = ctx.config.ball
        probe = load_probe(ctx.inputs["probe"])
        weights = verified_path(resolve(cfg.model))
        device = pick_device(ctx.options.get("device"))
        batch_size = int(ctx.options.get("batch_size", 8))
        model = load_tracknet(weights, device)
        log.info(
            "ball: %d frames @ %.2f fps, device=%s, seq_len=%d, batch=%d",
            probe.n_frames,
            probe.fps,
            device,
            model.seq_len,
            batch_size,
        )

        t0 = time.perf_counter()
        median = vendor.ball_inference().compute_median_bg(str(ctx.video.path))
        t_median = time.perf_counter() - t0
        scale = (probe.width / NET_W, probe.height / NET_H)
        xs: list[float] = []
        ys: list[float] = []
        confs: list[float] = []
        last_log = time.perf_counter()
        for idx, heat in predict_heatmaps(ctx.video.path, model, median, batch_size):
            pt = heatmap_to_point(heat, cfg.heatmap_threshold, scale)
            assert idx == len(xs), f"heatmaps out of order at frame {idx}"
            xs.append(pt[0] if pt else math.nan)
            ys.append(pt[1] if pt else math.nan)
            confs.append(pt[2] if pt else math.nan)
            if time.perf_counter() - last_log > 15:
                last_log = time.perf_counter()
                done = idx + 1
                rate = done / (last_log - t0)
                log.info("ball: %d/%d frames (%.1f fps)", done, probe.n_frames, rate)
        t_infer = time.perf_counter() - t0 - t_median

        x_arr, y_arr = np.asarray(xs), np.asarray(ys)
        track = kalman_filter(
            x_arr, y_arr, probe.fps, probe.height, cfg.max_residual_px, cfg.max_gap_frames
        )
        track = fill_gaps(track, cfg.max_gap_frames, probe.fps)
        df = build_frame(np.asarray(confs), track)
        out = write_ball_parquet(df, ctx.out_dir / "ball.parquet")

        n = len(df)
        elapsed = time.perf_counter() - t0
        write_json(
            ctx.out_dir / "summary.json",
            {
                "frames": n,
                "raw_detections": int(np.isfinite(x_arr).sum()),
                "visible_after_filter": int(df["visible"].sum()),
                "outliers_rejected": int(df["outlier"].sum()),
                "gap_filled": int(df["interpolated"].sum()),
                "not_visible": int(n - df["visible"].sum()),
                "device": str(device),
                "batch_size": batch_size,
                "seq_len": model.seq_len,
                "bg_mode": model.bg_mode,
                "weights": weights.name,
                "weights_sha256": sha256_file(weights),
                "median_bg_s": round(t_median, 2),
                "inference_s": round(t_infer, 2),
                "elapsed_s": round(elapsed, 2),
                "throughput_fps": round(n / elapsed, 2) if elapsed else None,
                "video_duration_s": probe.duration_s,
                "processing_s_per_video_min": round(elapsed / (probe.duration_s / 60), 2)
                if probe.duration_s
                else None,
            },
        )
        return out
