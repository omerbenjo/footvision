"""HTTP API (spec "API" table), in the order of the user flow:

upload (consent) -> calibration -> player crops -> name assignment -> process -> status ->
events -> review (PATCH touches) -> report -> player history.
"""

from __future__ import annotations

import base64
import json
import uuid
from datetime import datetime
from typing import Any, Literal

import cv2
import sqlalchemy as sa
from fastapi import APIRouter, HTTPException, Response, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from footvision.api.auth import UserDep, create_user, get_match, visible_matches, visible_player
from footvision.api.db import (
    ROLES,
    Consent,
    Correction,
    Match,
    MatchPlayer,
    Player,
    RallyRow,
    TouchRow,
)
from footvision.api.deps import ConfigDep, FrameReaderDep, QueueDep, StorageDep
from footvision.api.session import SessionDep
from footvision.api.settings import get_settings
from footvision.api.storage import video_key
from footvision.court import CourtClicks, Point, calibrate
from footvision.naming import Assignment, SlotName
from footvision.overlay import draw_court
from footvision.schemas import BodyPart, TouchType

router = APIRouter()
SLOTS = ("A1", "A2", "B1", "B2")
VIDEO_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime"}
BUSY = ("queued_preview", "previewing", "queued", "processing", "refreshing")


def _bad(msg: str, code: int = status.HTTP_422_UNPROCESSABLE_CONTENT) -> HTTPException:
    return HTTPException(code, msg)


# ----------------------------------------------------------------------------- users
class UserIn(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    role: Literal["player", "coach", "admin"] = "player"
    display_name: str | None = None


@router.post("/users", status_code=201)
def post_user(body: UserIn, user: UserDep, session: SessionDep) -> dict[str, Any]:
    """Admin only. The token is returned once; only its hash is stored."""
    if user.role != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "admin only")
    assert body.role in ROLES
    u, token = create_user(session, body.email, body.role, body.display_name)
    session.commit()
    return {"id": str(u.id), "email": u.email, "role": u.role, "token": token}


@router.get("/me")
def get_me(user: UserDep) -> dict[str, Any]:
    return {"id": str(user.id), "email": user.email, "role": user.role}


# ----------------------------------------------------------------------------- upload
class PlayerConsentIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    slot: str = Field(pattern=r"^[AB][12]$")
    name: str = Field(min_length=1, max_length=80)
    consent: bool  # explicit consent to processing
    adult: bool
    guardian_name: str | None = None
    guardian_consent: bool = False
    training_consent: bool = False  # separate consent: video may be used to train models


class MatchIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recorded_at: datetime | None = None
    location: str | None = Field(default=None, max_length=200)
    filename: str
    size_bytes: int = Field(gt=0)
    players: list[PlayerConsentIn]

    @model_validator(mode="after")
    def _check(self) -> MatchIn:
        if sorted(p.slot for p in self.players) != list(SLOTS):
            raise ValueError("give exactly the 4 players A1, A2, B1, B2")
        for p in self.players:
            if not p.consent:
                raise ValueError(f"{p.slot}: every player must consent explicitly")
            if not p.adult and not (p.guardian_name and p.guardian_consent):
                raise ValueError(f"{p.slot}: a player under 18 needs a parent's consent")
        return self


@router.post("/matches", status_code=201)
def post_match(
    body: MatchIn, user: UserDep, session: SessionDep, storage: StorageDep
) -> dict[str, Any]:
    """Create a match (with the 4 consents) and return presigned multipart upload URLs."""
    ext = "." + body.filename.rsplit(".", 1)[-1].lower() if "." in body.filename else ""
    if ext not in VIDEO_TYPES:
        raise _bad("upload an mp4 or mov file")
    s = get_settings()
    if body.size_bytes > s.max_upload_gb * (1 << 30):
        raise _bad(f"file larger than {s.max_upload_gb:g} GB")
    m = Match(
        recorded_at=body.recorded_at,
        location=body.location,
        owner_user_id=user.id,
        video_size=body.size_bytes,
        retention_days=s.retention_days,
        training_consent=all(p.training_consent for p in body.players),
        status="created",
        progress={},
    )
    session.add(m)
    session.flush()
    for p in body.players:
        session.add(
            Consent(
                match_id=m.id,
                slot=p.slot,
                name=p.name,
                adult=p.adult,
                guardian_name=p.guardian_name,
                processing=p.consent,
                training=p.training_consent,
                given_by_user_id=user.id,
            )
        )
    key = video_key(str(m.id), body.filename)
    plan = storage.start_upload(key, body.size_bytes, VIDEO_TYPES[ext])
    m.video_uri, m.upload_id = key, plan.upload_id
    session.commit()
    return {
        "match_id": str(m.id),
        "upload": {"upload_id": plan.upload_id, "part_size": plan.part_size, "parts": plan.parts},
    }


class Part(BaseModel):
    part_number: int = Field(ge=1, le=10_000)
    etag: str


class UploadDone(BaseModel):
    parts: list[Part] = Field(min_length=1)


@router.post("/matches/{match_id}/upload/complete")
def post_upload_complete(
    match_id: uuid.UUID, body: UploadDone, user: UserDep, session: SessionDep, storage: StorageDep
) -> dict[str, Any]:
    m = get_match(session, user, match_id, write=True)
    if m.status != "created" or not m.upload_id or not m.video_uri:
        raise _bad(f"no upload in progress (status {m.status})", status.HTTP_409_CONFLICT)
    storage.complete_upload(m.video_uri, m.upload_id, [p.model_dump() for p in body.parts])
    m.upload_id, m.status = None, "uploaded"
    session.commit()
    return {"status": m.status}


# ----------------------------------------------------------------------------- calibration
def _video_url(m: Match, storage: StorageDep) -> str:
    if not m.video_uri or m.video_deleted_at is not None or m.status == "created":
        raise _bad("the video is not available", status.HTTP_409_CONFLICT)
    return storage.presign_get(m.video_uri)


@router.get("/matches/{match_id}/frame", response_class=Response)
def get_frame(
    match_id: uuid.UUID,
    user: UserDep,
    session: SessionDep,
    storage: StorageDep,
    read_frame: FrameReaderDep,
    index: int = 0,
) -> Response:
    """A JPEG frame from the start of the video, for the court-click screen."""
    m = get_match(session, user, match_id)
    frame = read_frame(_video_url(m, storage), max(0, index))
    if frame is None:
        raise _bad("cannot read that frame", status.HTTP_404_NOT_FOUND)
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        raise _bad("cannot encode the frame", status.HTTP_500_INTERNAL_SERVER_ERROR)
    size = f"{frame.shape[1]}x{frame.shape[0]}"
    return Response(bytes(buf), media_type="image/jpeg", headers={"X-Frame-Size": size})


class CalibrationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    corners_px: list[Point] = Field(min_length=4, max_length=4)
    net_top_px: list[Point] = Field(min_length=2, max_length=2)
    size_m: float = Field(ge=8.0, le=9.0)
    image_size: tuple[int, int]
    frame_index: int = Field(default=0, ge=0)
    confirm: bool = False  # false: preview only (overlay); true: save and start tracking


@router.post("/matches/{match_id}/calibration")
def post_calibration(
    match_id: uuid.UUID,
    body: CalibrationIn,
    user: UserDep,
    session: SessionDep,
    storage: StorageDep,
    queue: QueueDep,
    read_frame: FrameReaderDep,
    config: ConfigDep,
) -> dict[str, Any]:
    """Compute H and the net check, draw the court on the frame for approval. With
    `confirm`, save the clicks and queue the tracking preview."""
    m = get_match(session, user, match_id, write=True)
    if m.status in BUSY:
        raise _bad(f"match is busy ({m.status})", status.HTTP_409_CONFLICT)
    clicks = CourtClicks(
        frame_index=body.frame_index,
        image_size=body.image_size,
        size_m=body.size_m,
        corners_px=body.corners_px,
        net_top_px=body.net_top_px,
    )
    try:
        cal = calibrate(clicks, config.court.net_height_m)
    except ValueError as exc:
        raise _bad(str(exc)) from exc
    out: dict[str, Any] = {"net_check": cal.net_check.model_dump(mode="json"), "saved": False}
    frame = read_frame(_video_url(m, storage), body.frame_index)
    if frame is not None:
        ok, buf = cv2.imencode(".png", draw_court(frame.copy(), cal))
        out["overlay_png_base64"] = base64.b64encode(bytes(buf)).decode() if ok else None
    if body.confirm:
        if not cal.net_check.ok:
            raise _bad(
                f"net check failed ({cal.net_check.max_error_m * 100:.0f} cm > "
                f"{cal.net_check.threshold_m * 100:.0f} cm): fix the clicks"
            )
        m.calibration = {
            "clicks": clicks.model_dump(mode="json"),
            "net_check": out["net_check"],
        }
        m.status, m.progress, m.error = "queued_preview", {}, None
        session.commit()
        out["saved"] = True
        out["job_id"] = queue.enqueue("preview", str(m.id))
    return out


# ----------------------------------------------------------------------------- players
@router.get("/matches/{match_id}/players/preview")
def get_players_preview(
    match_id: uuid.UUID, user: UserDep, session: SessionDep, storage: StorageDep
) -> dict[str, Any]:
    m = get_match(session, user, match_id)
    if not m.players_summary:
        raise _bad(f"tracking preview not ready (status {m.status})", status.HTTP_409_CONFLICT)
    slots = {}
    for slot, info in m.players_summary["slots"].items():
        key = info.get("preview_key")
        slots[slot] = {
            "team": info["team"],
            "track_ids": info["track_ids"],
            "frames": info["frames"],
            "image_url": storage.presign_get(key) if key else None,
        }
    consents = session.scalars(sa.select(Consent).where(Consent.match_id == m.id))
    return {
        "slots": slots,
        "names": {c.slot: c.name for c in consents},
        "low_reliability": m.low_reliability,
        "reasons": m.players_summary.get("reasons", []),
        "needs_recalibration_from": m.players_summary.get("needs_recalibration_from"),
    }


class SlotIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=80)
    slot: str = Field(pattern=r"^[AB][12]$")
    player_id: uuid.UUID | None = None  # an existing player (for history across matches)


class PlayersIn(BaseModel):
    slots: dict[str, SlotIn]  # detected slot (crop) -> final slot + name


@router.put("/matches/{match_id}/players")
def put_players(
    match_id: uuid.UUID, body: PlayersIn, user: UserDep, session: SessionDep
) -> dict[str, Any]:
    m = get_match(session, user, match_id, write=True)
    if m.status in BUSY:
        raise _bad(f"match is busy ({m.status})", status.HTTP_409_CONFLICT)
    if sorted(v.slot for v in body.slots.values()) != list(SLOTS):
        raise _bad("assign all 4 final slots A1, A2, B1, B2 exactly once")
    try:
        Assignment(slots={k: SlotName(name=v.name, slot=v.slot) for k, v in body.slots.items()})
    except ValidationError as exc:
        raise _bad(str(exc)) from exc
    summary = (m.players_summary or {}).get("slots", {})
    session.execute(sa.delete(MatchPlayer).where(MatchPlayer.match_id == m.id))
    assignment: dict[str, Any] = {}
    for detected, v in body.slots.items():
        if v.player_id is not None:
            player = visible_player(session, user, v.player_id)
        else:
            player = Player(name=v.name, owner_user_id=user.id)
            session.add(player)
            session.flush()
        session.add(
            MatchPlayer(
                match_id=m.id,
                slot=v.slot,
                player_id=player.id,
                track_ids=summary.get(detected, {}).get("track_ids", []),
            )
        )
        assignment[detected] = {"name": v.name, "slot": v.slot, "player_id": str(player.id)}
    m.player_assignment = assignment
    if m.status == "awaiting_players":
        m.status = "ready"
    session.commit()
    return {"status": m.status, "players": assignment}


@router.post("/matches/{match_id}/process", status_code=202)
def post_process(
    match_id: uuid.UUID, user: UserDep, session: SessionDep, queue: QueueDep
) -> dict[str, Any]:
    m = get_match(session, user, match_id, write=True)
    if m.status in BUSY:
        raise _bad(f"already {m.status}", status.HTTP_409_CONFLICT)
    if not m.calibration or not m.player_assignment:
        raise _bad("calibrate the court and assign the players first", status.HTTP_409_CONFLICT)
    m.status, m.error, m.progress = "queued", None, {}
    session.commit()
    return {"status": m.status, "job_id": queue.enqueue("process", str(m.id))}


@router.get("/matches/{match_id}/status")
def get_status(match_id: uuid.UUID, user: UserDep, session: SessionDep) -> dict[str, Any]:
    m = get_match(session, user, match_id)
    return {
        "status": m.status,
        "progress": m.progress,
        "error": m.error,
        "degraded": m.degraded,
        "low_reliability": m.low_reliability,
        "pipeline_version": m.pipeline_version,
        "video_deleted": m.video_deleted_at is not None,
        # spec: if the camera moved, ask to re-calibrate from that frame
        "needs_recalibration_from": (m.players_summary or {}).get("needs_recalibration_from"),
    }


@router.get("/matches")
def list_matches(user: UserDep, session: SessionDep) -> list[dict[str, Any]]:
    rows = session.scalars(
        sa.select(Match).where(Match.id.in_(visible_matches(user))).order_by(Match.created_at)
    )
    return [
        {
            "id": str(m.id),
            "recorded_at": m.recorded_at.isoformat() if m.recorded_at else None,
            "location": m.location,
            "status": m.status,
        }
        for m in rows
    ]


@router.delete("/matches/{match_id}", status_code=204)
def delete_match(
    match_id: uuid.UUID, user: UserDep, session: SessionDep, storage: StorageDep
) -> Response:
    """Delete the match, its video, outputs and clips (privacy: right to erasure)."""
    m = get_match(session, user, match_id, write=True)
    if m.status in BUSY:
        raise _bad(f"match is busy ({m.status})", status.HTTP_409_CONFLICT)
    if m.upload_id and m.video_uri:
        storage.abort_upload(m.video_uri, m.upload_id)
    storage.delete_prefix(f"matches/{m.id}/")
    session.delete(m)
    session.commit()
    return Response(status_code=204)


# ----------------------------------------------------------------------------- events
def _touch_json(t: TouchRow) -> dict[str, Any]:
    return {
        "id": str(t.id),
        "frame": t.frame,
        "player": t.player_slot,
        "body_part": t.body_part,
        "type": t.type,
        "court_xy": [t.court_x, t.court_y] if t.court_x is not None else None,
        "confidence": t.confidence,
        "corrected": t.corrected,
        "body_part_low_confidence": t.body_part_low_confidence,
    }


@router.get("/matches/{match_id}/events")
def get_events(match_id: uuid.UUID, user: UserDep, session: SessionDep) -> dict[str, Any]:
    m = get_match(session, user, match_id)
    rallies = list(
        session.scalars(
            sa.select(RallyRow).where(RallyRow.match_id == m.id).order_by(RallyRow.start_frame)
        )
    )
    touches: dict[uuid.UUID, list[TouchRow]] = {r.id: [] for r in rallies}
    if rallies:
        q = sa.select(TouchRow).where(TouchRow.rally_id.in_(touches)).order_by(TouchRow.frame)
        for t in session.scalars(q):
            touches[t.rally_id].append(t)
    return {
        "fps": m.fps,
        "rallies": [
            {
                "id": str(r.id),
                "index": r.rally_index,
                "start_frame": r.start_frame,
                "end_frame": r.end_frame,
                "serving_team": r.serving_team,
                "winner_team": r.winner_team,
                "end_reason": r.end_reason,
                "landing_xy": [r.landing_x, r.landing_y] if r.landing_x is not None else None,
                "uncertain": r.uncertain,
                "fault": r.fault,
                "touches": [_touch_json(t) for t in touches[r.id]],
            }
            for r in rallies
        ],
    }


class TouchPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    player: str | None = Field(default=None, pattern=r"^[AB][12]$")
    body_part: BodyPart | None = None
    type: TouchType | None = None


@router.patch("/touches/{touch_id}")
def patch_touch(
    touch_id: uuid.UUID, body: TouchPatch, user: UserDep, session: SessionDep, queue: QueueDep
) -> dict[str, Any]:
    """Correct a touch. Each changed field is stored as a correction (a training label) and
    stats + insights are recomputed in the background."""
    t = session.get(TouchRow, touch_id)
    rally = session.get(RallyRow, t.rally_id) if t else None
    if t is None or rally is None:
        raise _bad("touch not found", status.HTTP_404_NOT_FOUND)
    m = get_match(session, user, rally.match_id, write=True)
    changes = {
        "player_slot": body.player,
        "body_part": body.body_part.value if body.body_part else None,
        "type": body.type.value if body.type else None,
    }
    changed = False
    for field, new in changes.items():
        old = getattr(t, field)
        if new is None or new == old:
            continue
        session.add(
            Correction(
                touch_id=t.id,
                match_id=m.id,
                frame=t.frame,
                touch_key=t.touch_key,
                field=field,
                old_value=old,
                new_value=new,
                user_id=user.id,
            )
        )
        setattr(t, field, new)
        changed = True
    out: dict[str, Any] = {"touch": _touch_json(t), "refresh_job": None}
    if changed:
        t.corrected = True
        out["touch"] = _touch_json(t)
        session.commit()
        if m.status == "done":
            m.status = "queued"
            session.commit()
            out["refresh_job"] = queue.enqueue("refresh", str(m.id))
    return out


# ----------------------------------------------------------------------------- report
def history_rows(session: SessionDep, player_id: uuid.UUID) -> list[dict[str, Any]]:
    q = (
        sa.select(MatchPlayer, Match)
        .join(Match, Match.id == MatchPlayer.match_id)
        .where(MatchPlayer.player_id == player_id, MatchPlayer.stats.is_not(None))
        .order_by(sa.func.coalesce(Match.recorded_at, Match.created_at))
    )
    out = []
    for mp, m in session.execute(q):
        s = mp.stats or {}
        out.append(
            {
                "match_id": str(m.id),
                "recorded_at": (m.recorded_at or m.created_at).isoformat(),
                "location": m.location,
                "slot": mp.slot,
                "distance_in_play_m": s.get("distance_in_play_m"),
                "touches": s.get("touches"),
                "serve_win_pct": s.get("serves", {}).get("win_pct"),
                "reception_win_pct": s.get("receptions", {}).get("win_pct"),
                "attack_win_pct": s.get("attacks", {}).get("win_pct"),
                "shark_attacks": s.get("shark_attacks"),
                "touches_by_body_part": s.get("touches_by_body_part"),
            }
        )
    return out


@router.get("/matches/{match_id}/report")
def get_report(
    match_id: uuid.UUID, user: UserDep, session: SessionDep, storage: StorageDep
) -> dict[str, Any]:
    """report.json with presigned clip/HTML links and each player's previous matches."""
    m = get_match(session, user, match_id)
    if not m.report_prefix:
        raise _bad(f"no report yet (status {m.status})", status.HTTP_409_CONFLICT)
    report: dict[str, Any] = json.loads(storage.read_bytes(m.report_prefix + "report.json"))
    for ins in report.get("insights", []):
        for c in ins.get("clips", []):
            c["url"] = storage.presign_get(m.report_prefix + c["path"])
    report["html_url"] = storage.presign_get(m.report_prefix + "report.html")
    history: dict[str, Any] = {}
    for mp in session.scalars(sa.select(MatchPlayer).where(MatchPlayer.match_id == m.id)):
        past = [h for h in history_rows(session, mp.player_id) if h["match_id"] != str(m.id)]
        history[mp.slot] = {"player_id": str(mp.player_id), "matches": past}
    report["history"] = history
    report["degraded"] = m.degraded
    return report


@router.get("/players/{player_id}/history")
def get_history(player_id: uuid.UUID, user: UserDep, session: SessionDep) -> dict[str, Any]:
    p = visible_player(session, user, player_id)
    visible = {str(i) for i in session.scalars(visible_matches(user))}
    rows = [h for h in history_rows(session, p.id) if h["match_id"] in visible]
    return {"player_id": str(p.id), "name": p.name, "matches": rows}
