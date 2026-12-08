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
from footvision.evaluation.events import (
    TouchCounts,
    court_errors,
    id_switches,
    interval_iou,
    load_court_points_csv,
    load_players_csv,
    load_rallies_csv,
    load_touches_csv,
    rally_metrics,
    touch_counts,
    touches_from_events,
)
from footvision.evaluation.manifest import EvalEntry, load_manifest, resolve_relative
from footvision.evaluation.targets import ATTRIBUTION, BODY_PART, COURT, PLAYERS, RALLY, TOUCHES
from footvision.paths import outputs_dir, project_root
from footvision.stages.ball import read_ball_parquet
from footvision.stages.common import load_mapper
from footvision.stages.players import read_players_parquet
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


# --------------------------------------------------------------------------- events
def _run_dir(entry: EvalEntry, base: Path, outputs_root: Path) -> Path:
    if entry.run_dir is not None:
        return resolve_relative(base, entry.run_dir)
    if entry.video is None:
        raise EvalError(f"{entry.id}: give `video` or `run_dir`")
    return outputs_root / video_ref(resolve_relative(base, entry.video)).video_id


def _need(path: Path, entry: EvalEntry) -> Path:
    if not path.is_file():
        raise EvalError(f"{entry.id}: no predictions at {path} (run `footvision run`)")
    return path


def _store(
    key: str, pipeline_version: str, results_dir: Path, result: dict[str, Any]
) -> dict[str, Any]:
    results_dir = resolve_relative(project_root(), results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"{pipeline_version}.json"
    existing: dict[str, Any] = json.loads(out.read_text()) if out.is_file() else {}
    existing[key] = {
        "pipeline_version": pipeline_version,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **result,
    }
    out.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return {**existing[key], "results_path": str(out)}


def _entries(manifest_path: Path, field: str) -> tuple[Path, list[EvalEntry]]:
    base = project_root()
    manifest = load_manifest(resolve_relative(base, manifest_path))
    entries = [e for e in manifest.videos if getattr(e, field) is not None]
    if not entries:
        raise EvalError(f"no entries with `{field}` annotations in {manifest_path}")
    return base, entries


def _pred_rallies(run: Path, entry: EvalEntry) -> list[tuple[int, int]]:
    data = json.loads(_need(run / "rally" / "rallies.json", entry).read_text())
    return [(int(r["start_frame"]), int(r["end_frame"])) for r in data["rallies"]]


def eval_rally(
    manifest_path: Path, pipeline_version: str, results_dir: Path, outputs_root: Path | None = None
) -> dict[str, Any]:
    base, entries = _entries(manifest_path, "rallies")
    per_video: dict[str, Any] = {}
    ious: list[float] = []
    for e in entries:
        assert e.rallies is not None
        gt = load_rallies_csv(resolve_relative(base, e.rallies))
        pred = _pred_rallies(_run_dir(e, base, outputs_root or outputs_dir()), e)
        per_video[e.id] = rally_metrics(gt, pred)
        ious += [max((interval_iou(g, p) for p in pred), default=0.0) for g in gt]
    overall = {"mean_iou": round(sum(ious) / len(ious), 4) if ious else None, "n_gt": len(ious)}
    return _store(
        "rally",
        pipeline_version,
        results_dir,
        {"metric": RALLY.metric, "target": RALLY.target, "videos": per_video, "overall": overall},
    )


def eval_touches(
    manifest_path: Path, pipeline_version: str, results_dir: Path, outputs_root: Path | None = None
) -> dict[str, Any]:
    base, entries = _entries(manifest_path, "touches")
    per_video: dict[str, Any] = {}
    total = TouchCounts()
    for e in entries:
        assert e.touches is not None
        gt = load_touches_csv(resolve_relative(base, e.touches))
        run = _run_dir(e, base, outputs_root or outputs_dir())
        events = json.loads(_need(run / "touches" / "match_events.json", e).read_text())
        counts = touch_counts(gt, touches_from_events(events))
        total = total + counts
        per_video[e.id] = counts.to_json()
    targets = {m.metric: m.target for m in (TOUCHES, ATTRIBUTION, BODY_PART)}
    return _store(
        "touches",
        pipeline_version,
        results_dir,
        {"targets": targets, "videos": per_video, "overall": total.to_json()},
    )


def eval_players(
    manifest_path: Path, pipeline_version: str, results_dir: Path, outputs_root: Path | None = None
) -> dict[str, Any]:
    base = project_root()
    manifest = load_manifest(resolve_relative(base, manifest_path))
    entries = [e for e in manifest.videos if e.players is not None or e.court_points is not None]
    if not entries:
        raise EvalError(f"no entries with `players` or `court_points` in {manifest_path}")
    per_video: dict[str, Any] = {}
    switches = rallies = 0
    errors: list[float] = []
    for e in entries:
        run = _run_dir(e, base, outputs_root or outputs_dir())
        out: dict[str, Any] = {}
        if e.players is not None:
            gt = load_players_csv(resolve_relative(base, e.players))
            pred = read_players_parquet(_need(run / "players" / "players.parquet", e))
            spans = (
                load_rallies_csv(resolve_relative(base, e.rallies))
                if e.rallies is not None
                else _pred_rallies(run, e)
            )
            out["tracking"] = id_switches(gt, pred, spans)
            switches += out["tracking"]["id_switches"]
            rallies += out["tracking"]["rallies"]
        if e.court_points is not None:
            pts = load_court_points_csv(resolve_relative(base, e.court_points))
            mapper = load_mapper(
                _need(run / "court" / "calibration.json", e), run / "motion" / "motion.json"
            )
            out["court"] = court_errors(pts, mapper.to_court_point)
            errors += [out["court"]["mean_m"]] * out["court"]["n"] if out["court"]["n"] else []
        per_video[e.id] = out
    overall = {
        "switches_per_rally": round(switches / rallies, 4) if rallies else None,
        "court_mean_error_m": round(sum(errors) / len(errors), 4) if errors else None,
    }
    return _store(
        "players",
        pipeline_version,
        results_dir,
        {
            "targets": {PLAYERS.metric: PLAYERS.target, COURT.metric: COURT.target},
            "videos": per_video,
            "overall": overall,
        },
    )
