"""Worker jobs (run by RQ on the GPU machine; `footvision worker`).

* `preview_job`: download the video, write the user's court clicks, run the DAG up to
  `players`, upload one crop per slot -> status `awaiting_players`.
* `process_job`: write the name assignment, run the whole DAG, ingest events / stats /
  insights into Postgres and upload the report + clips -> `done`. If a late stage fails
  (pose .. insights), a degraded report with rallies and heatmaps is produced instead
  (spec reliability) -> `done` with `degraded` set.
* `refresh_job`: write the user's touch corrections and re-run stats + insights only.

Per-stage progress goes to `matches.progress` as the DAG runs. Each stage is idempotent
and cached, so an RQ retry resumes where the failure happened.
"""

from __future__ import annotations

import logging
import mimetypes
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from footvision.api.db import InsightRow, Match, MatchPlayer, RallyRow, TouchRow
from footvision.api.settings import Settings, get_settings
from footvision.api.storage import S3Storage, Storage, report_prefix
from footvision.config import PipelineConfig, load_pipeline_config
from footvision.corrections import TouchCorrection, save_corrections
from footvision.court import CourtClicks
from footvision.naming import Assignment, SlotName, save_assignment
from footvision.pipeline.dag import META_NAME, RunReport, Stage, run_dag
from footvision.pipeline.version import pipeline_version
from footvision.schemas import MatchEvents
from footvision.stages.base import read_json
from footvision.stages.court import save_clicks
from footvision.video import VideoRef, video_ref

log = logging.getLogger(__name__)

# Spec: a late failure must not take the report down. Up to `rally` everything is required.
REQUIRED_TARGET = "rally"
FINAL_TARGET = "insights"
HEATMAP_FREE = ("heatmap",)  # left out of match_players.stats (kept in the report)
PAYLOAD_KEYS = ("subject", "facts", "score", "rallies", "title", "source")


class JobError(RuntimeError):
    pass


RunFn = Callable[..., RunReport]


@dataclass
class WorkerEnv:
    settings: Settings
    sessions: sessionmaker[Session]
    storage: Storage
    config: PipelineConfig
    stages: list[Stage] = field(default_factory=list)
    run: RunFn = run_dag
    options: dict[str, Any] = field(default_factory=lambda: {"interactive": False})


def default_env() -> WorkerEnv:
    from footvision.api.session import session_factory
    from footvision.stages import all_stages

    s = get_settings()
    return WorkerEnv(s, session_factory(), S3Storage(s), load_pipeline_config(), all_stages())


# ----------------------------------------------------------------------------- helpers
def _now() -> datetime:
    return datetime.now(UTC)


def _load(session: Session, match_id: str) -> Match:
    m = session.get(Match, uuid.UUID(match_id))
    if m is None:
        raise JobError(f"match {match_id} not found")
    return m


def _config(env: WorkerEnv, m: Match) -> PipelineConfig:
    """The pipeline config with the court size the user chose at calibration."""
    size = float((m.calibration or {}).get("clicks", {}).get("size_m", env.config.court.size_m))
    court = env.config.court.model_copy(update={"size_m": size})
    return env.config.model_copy(update={"court": court})


def _prepare(env: WorkerEnv, m: Match) -> tuple[VideoRef, Path]:
    if not m.video_uri:
        raise JobError("no uploaded video")
    local = env.settings.work_dir / "videos" / str(m.id) / Path(m.video_uri).name
    if not local.is_file():
        if m.video_deleted_at is not None:
            raise JobError("the source video was deleted (retention period); cannot re-run")
        env.storage.download(m.video_uri, local)
    ref = video_ref(local)
    run_dir = env.settings.work_dir / "outputs" / ref.video_id
    m.video_id = ref.video_id
    clicks = (m.calibration or {}).get("clicks")
    if clicks is None:
        raise JobError("court not calibrated")
    save_clicks(run_dir, CourtClicks.model_validate(clicks))
    if m.player_assignment:
        slots = {k: SlotName.model_validate(v) for k, v in m.player_assignment.items()}
        save_assignment(run_dir, Assignment(slots=slots))
    return ref, run_dir


def _progress(session: Session, m: Match) -> Callable[[str, str, float], None]:
    def on_event(stage: str, state: str, elapsed: float) -> None:
        prog = dict(m.progress or {})
        prog[stage] = {"state": state, "elapsed_s": round(elapsed, 2), "at": _now().isoformat()}
        m.progress = prog
        session.commit()

    return on_event


def _run(
    env: WorkerEnv, session: Session, m: Match, ref: VideoRef, run_dir: Path, target: str
) -> RunReport:
    cfg = _config(env, m)
    pv = pipeline_version(cfg)
    m.pipeline_version = pv
    return env.run(
        env.stages,
        ref,
        cfg,
        run_dir,
        pv,
        targets=[target],
        options=env.options,
        on_event=_progress(session, m),
    )


def _notify(env: WorkerEnv, m: Match) -> None:
    url = env.settings.notify_webhook_url
    if not url:
        return
    import httpx

    try:
        httpx.post(url, json={"match_id": str(m.id), "status": m.status}, timeout=5.0)
    except httpx.HTTPError as exc:
        log.warning("notification webhook failed: %s", exc)


def _fail(env: WorkerEnv, session: Session, m: Match, exc: BaseException) -> None:
    session.rollback()
    m.status = "failed"
    m.error = f"{type(exc).__name__}: {exc}"[:2000]
    session.commit()
    _notify(env, m)


# ----------------------------------------------------------------------------- preview
def preview_job(match_id: str, env: WorkerEnv | None = None) -> None:
    env = env or default_env()
    with env.sessions() as session:
        m = _load(session, match_id)
        try:
            m.status, m.error = "previewing", None
            session.commit()
            ref, run_dir = _prepare(env, m)
            _run(env, session, m, ref, run_dir, "players")
            probe = read_json(run_dir / "probe" / "probe.json")
            m.fps, m.low_reliability = probe["fps"], probe["low_reliability"]
            summary = read_json(run_dir / "players" / "players.json")
            slots: dict[str, Any] = {}
            for slot, info in summary["slots"].items():
                rel = summary.get("previews", {}).get(slot)
                key = None
                if rel:
                    key = env.storage.upload(
                        run_dir / "players" / rel,
                        f"matches/{m.id}/previews/{slot}.jpg",
                        "image/jpeg",
                    )
                slots[slot] = {**info, "preview_key": key}
            motion_path = run_dir / "motion" / "motion.json"
            moved = (
                read_json(motion_path).get("needs_recalibration_from")
                if motion_path.is_file()
                else None
            )
            m.players_summary = {
                "slots": slots,
                "reasons": probe.get("reasons", []),
                "needs_recalibration_from": moved,
            }
            m.status = "awaiting_players"
            session.commit()
        except Exception as exc:
            _fail(env, session, m, exc)
            raise


# ----------------------------------------------------------------------------- process
def process_job(match_id: str, env: WorkerEnv | None = None) -> None:
    env = env or default_env()
    with env.sessions() as session:
        m = _load(session, match_id)
        try:
            m.status, m.error, m.degraded, m.progress = "processing", None, None, {}
            session.commit()
            ref, run_dir = _prepare(env, m)
            _run(env, session, m, ref, run_dir, REQUIRED_TARGET)
            try:
                _run(env, session, m, ref, run_dir, FINAL_TARGET)
                out = run_dir / "insights"
                events_path = run_dir / "stats" / "match_events.named.json"
                stats_path = run_dir / "stats" / "stats.json"
            except Exception as exc:  # late stage: degrade instead of failing the match
                log.exception("late stage failed; producing the degraded report")
                failed = _failed_stage(m) or type(exc).__name__
                from footvision.analytics.degraded import degraded_report

                cfg = _config(env, m)
                degraded_report(run_dir, ref.video_id, m.pipeline_version or "", cfg, failed)
                m.degraded = failed
                out = run_dir / "degraded"
                events_path = out / "match_events.named.json"
                stats_path = out / "stats.json"
            ingest(
                session,
                m,
                MatchEvents.model_validate(read_json(events_path)),
                read_json(stats_path),
                read_json(out / "insights.json")["insights"]
                if (out / "insights.json").is_file()
                else [],
            )
            upload_report(env.storage, m, out)
            m.status = "done"
            session.commit()
            _notify(env, m)
        except Exception as exc:
            _fail(env, session, m, exc)
            raise


def _failed_stage(m: Match) -> str | None:
    return next((k for k, v in (m.progress or {}).items() if v.get("state") == "failed"), None)


# ----------------------------------------------------------------------------- refresh
def refresh_job(match_id: str, env: WorkerEnv | None = None) -> None:
    """Re-run stats + insights with the corrections stored in the DB."""
    env = env or default_env()
    with env.sessions() as session:
        m = _load(session, match_id)
        try:
            m.status = "refreshing"
            session.commit()
            ref, run_dir = _prepare(env, m)
            save_corrections(run_dir, corrections_from_db(session, m))
            _run(env, session, m, ref, run_dir, FINAL_TARGET)
            out = run_dir / "insights"
            stats = read_json(run_dir / "stats" / "stats.json")
            insights = read_json(out / "insights.json")["insights"]
            _store_stats(session, m, stats)
            _store_insights(session, m, insights)
            upload_report(env.storage, m, out)
            m.status = "done"
            session.commit()
        except Exception as exc:
            _fail(env, session, m, exc)
            raise


def corrections_from_db(session: Session, m: Match) -> dict[str, TouchCorrection]:
    rows = session.scalars(
        sa.select(TouchRow)
        .join(RallyRow, RallyRow.id == TouchRow.rally_id)
        .where(RallyRow.match_id == m.id, TouchRow.corrected.is_(True))
    )
    return {
        t.touch_key: TouchCorrection.model_validate(
            {"player": t.player_slot, "body_part": t.body_part, "type": t.type}
        )
        for t in rows
        if t.touch_key
    }


# ----------------------------------------------------------------------------- ingest
def ingest(
    session: Session,
    m: Match,
    events: MatchEvents,
    stats: dict[str, Any],
    insights: list[dict[str, Any]],
) -> None:
    """Replace this match's rallies/touches/insights/stats with a run's results."""
    session.execute(sa.delete(RallyRow).where(RallyRow.match_id == m.id))
    for r in events.rallies:
        row = RallyRow(
            match_id=m.id,
            rally_index=r.rally_id,
            start_frame=r.start_frame,
            end_frame=r.end_frame,
            serving_team=r.serving_team,
            winner_team=r.winner_team,
            end_reason=r.end_reason,
            landing_x=r.landing_xy[0] if r.landing_xy else None,
            landing_y=r.landing_xy[1] if r.landing_xy else None,
            uncertain=r.uncertain,
            fault=r.fault,
        )
        session.add(row)
        session.flush()
        for t in r.touches:
            session.add(
                TouchRow(
                    rally_id=row.id,
                    frame=t.frame,
                    player_slot=t.player,
                    body_part=t.body_part.value,
                    type=t.type.value,
                    court_x=t.court_xy[0] if t.court_xy else None,
                    court_y=t.court_xy[1] if t.court_xy else None,
                    confidence=t.confidence,
                    touch_key=t.touch_id,
                    corrected=t.corrected,
                    body_part_low_confidence=t.body_part_low_confidence,
                )
            )
    _store_stats(session, m, stats)
    _store_insights(session, m, insights)
    session.flush()


def _store_stats(session: Session, m: Match, stats: dict[str, Any]) -> None:
    for mp in session.scalars(sa.select(MatchPlayer).where(MatchPlayer.match_id == m.id)):
        s = stats["players"].get(mp.slot)
        if s is not None:
            mp.stats = {k: v for k, v in s.items() if k not in HEATMAP_FREE}


def _store_insights(session: Session, m: Match, insights: list[dict[str, Any]]) -> None:
    session.execute(sa.delete(InsightRow).where(InsightRow.match_id == m.id))
    by_slot = {
        mp.slot: mp.player_id
        for mp in session.scalars(sa.select(MatchPlayer).where(MatchPlayer.match_id == m.id))
    }
    prefix = report_prefix(str(m.id))
    for ins in insights:
        session.add(
            InsightRow(
                match_id=m.id,
                player_id=by_slot.get(ins.get("subject", "")),
                rule_id=ins["rule_id"],
                payload={k: ins[k] for k in PAYLOAD_KEYS if k in ins},
                text=ins.get("text"),
                clip_uris=[prefix + c["path"] for c in ins.get("clips", [])],
            )
        )


def upload_report(storage: Storage, m: Match, out: Path) -> None:
    """report.json, report.html and clips/*.mp4 under matches/<id>/report/."""
    prefix = report_prefix(str(m.id))
    storage.delete_prefix(prefix)
    for path in sorted(out.rglob("*")):
        if path.is_file() and (path.suffix in (".json", ".html", ".mp4")):
            rel = path.relative_to(out).as_posix()
            if rel == META_NAME:
                continue
            storage.upload(path, prefix + rel, mimetypes.guess_type(path.name)[0])
    m.report_prefix = prefix
