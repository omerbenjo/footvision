"""Eval harness: run metrics over the test-set manifest and store results per pipeline_version."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from footvision.evaluation.ball import (
    BASE_TOLERANCE_PX,
    BallCounts,
    count_frames,
    load_tracknet_csv,
    metrics,
    scaled_tolerance,
)
from footvision.evaluation.manifest import EvalEntry, load_manifest, resolve_relative
from footvision.paths import outputs_dir, project_root
from footvision.stages.ball import read_ball_parquet
from footvision.video import video_ref


class EvalError(RuntimeError):
    pass


def _video_height(entry: EvalEntry, base: Path) -> int:
    if entry.height is not None:
        return entry.height
    if entry.video is None:
        raise EvalError(f"{entry.id}: give `video` or `height`")
    cap = cv2.VideoCapture(str(resolve_relative(base, entry.video)))
    try:
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if h <= 0:
        raise EvalError(f"{entry.id}: cannot read video height")
    return h


def _pred_path(entry: EvalEntry, base: Path, outputs_root: Path) -> Path:
    if entry.pred is not None:
        return resolve_relative(base, entry.pred)
    if entry.video is None:
        raise EvalError(f"{entry.id}: give `video` or `pred`")
    ref = video_ref(resolve_relative(base, entry.video))
    return outputs_root / ref.video_id / "ball" / "ball.parquet"


def eval_ball(
    manifest_path: Path,
    pipeline_version: str,
    results_dir: Path,
    outputs_root: Path | None = None,
) -> dict[str, Any]:
    base = project_root()
    manifest = load_manifest(resolve_relative(base, manifest_path))
    entries = [e for e in manifest.videos if e.ball is not None]
    if not entries:
        raise EvalError(f"no entries with ball annotations in {manifest_path}")
    per_video: dict[str, Any] = {}
    total = BallCounts()
    for e in entries:
        assert e.ball is not None
        pred_path = _pred_path(e, base, outputs_root or outputs_dir())
        if not pred_path.is_file():
            raise EvalError(f"{e.id}: no predictions at {pred_path} (run `footvision run`)")
        tol = scaled_tolerance(_video_height(e, base))
        gt = load_tracknet_csv(resolve_relative(base, e.ball), e.ball_visibility)
        counts = count_frames(gt, read_ball_parquet(pred_path), tol)
        total = total + counts
        per_video[e.id] = {**metrics(counts).to_json(), "tolerance_px": round(tol, 3)}

    result = {
        "pipeline_version": pipeline_version,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "manifest": str(manifest_path),
        "metric": f"TrackNet P/R/F1, tolerance {BASE_TOLERANCE_PX:g}px @1080p (scaled)",
        "videos": per_video,
        "overall": metrics(total).to_json(),
    }
    results_dir = resolve_relative(base, results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"{pipeline_version}.json"
    existing: dict[str, Any] = json.loads(out.read_text()) if out.is_file() else {}
    existing["ball"] = result
    out.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    result["results_path"] = str(out)
    return result
