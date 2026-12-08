"""Data model (spec "מודל נתונים"), plus users, consents and processing state (migration 0002).

Column types are portable: JSONB / ARRAY / UUID on Postgres (production, Alembic
migrations), JSON / CHAR on SQLite (unit tests). Ids get a Python-side uuid4 default in
addition to the server default of the migrations.

`pipeline_version` on matches lets old matches be re-processed when a model improves and
results be compared across versions.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SLOTS = ("A1", "A2", "B1", "B2")
TEAMS = ("A", "B")
ROLES = ("player", "coach", "admin")

Json = sa.JSON().with_variant(JSONB(), "postgresql")
IntList = sa.JSON().with_variant(ARRAY(sa.Integer()), "postgresql")
TextList = sa.JSON().with_variant(ARRAY(sa.Text()), "postgresql")


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(
        sa.Uuid, primary_key=True, default=uuid.uuid4, server_default=sa.text("gen_random_uuid()")
    )


def _created() -> Mapped[datetime]:
    return mapped_column(sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False)


class Base(DeclarativeBase):
    pass


class User(Base):
    """An account. Auth is a bearer token; only its sha256 is stored."""

    __tablename__ = "users"
    __table_args__ = (sa.CheckConstraint(f"role IN {ROLES}", name="ck_users_role"),)
    id: Mapped[uuid.UUID] = _uuid_pk()
    email: Mapped[str] = mapped_column(sa.Text, unique=True, nullable=False)
    display_name: Mapped[str | None] = mapped_column(sa.Text)
    role: Mapped[str] = mapped_column(sa.Text, server_default="player", nullable=False)
    token_hash: Mapped[str] = mapped_column(sa.String(64), unique=True, nullable=False)
    created_at: Mapped[datetime] = _created()


class Match(Base):
    __tablename__ = "matches"
    id: Mapped[uuid.UUID] = _uuid_pk()
    recorded_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    location: Mapped[str | None] = mapped_column(sa.Text)
    video_uri: Mapped[str | None] = mapped_column(sa.Text)
    fps: Mapped[float | None] = mapped_column(sa.Float)
    calibration: Mapped[dict[str, Any] | None] = mapped_column(Json)
    status: Mapped[str] = mapped_column(sa.Text, server_default="created", nullable=False)
    pipeline_version: Mapped[str | None] = mapped_column(sa.Text)
    created_at: Mapped[datetime] = _created()
    # 0002
    owner_user_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("users.id", ondelete="SET NULL"), index=True
    )
    video_size: Mapped[int | None] = mapped_column(sa.BigInteger)
    upload_id: Mapped[str | None] = mapped_column(sa.Text)
    video_deleted_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    retention_days: Mapped[int] = mapped_column(sa.Integer, server_default="30", nullable=False)
    training_consent: Mapped[bool] = mapped_column(
        sa.Boolean, server_default=sa.false(), nullable=False
    )
    low_reliability: Mapped[bool] = mapped_column(
        sa.Boolean, server_default=sa.false(), nullable=False
    )
    progress: Mapped[dict[str, Any]] = mapped_column(Json, default=dict, nullable=False)
    error: Mapped[str | None] = mapped_column(sa.Text)
    player_assignment: Mapped[dict[str, Any] | None] = mapped_column(Json)
    players_summary: Mapped[dict[str, Any] | None] = mapped_column(Json)
    report_prefix: Mapped[str | None] = mapped_column(sa.Text)
    degraded: Mapped[str | None] = mapped_column(sa.Text)  # failed late stage, if any
    video_id: Mapped[str | None] = mapped_column(sa.Text)  # pipeline video id (cache dir)


class Consent(Base):
    """Explicit consent of each of the 4 players, given on the upload screen (spec privacy).
    Minors need a guardian. Training use needs a separate consent."""

    __tablename__ = "consents"
    __table_args__ = (
        sa.CheckConstraint(f"slot IN {SLOTS}", name="ck_consents_slot"),
        sa.UniqueConstraint("match_id", "slot", name="uq_consents_slot"),
    )
    id: Mapped[uuid.UUID] = _uuid_pk()
    match_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("matches.id", ondelete="CASCADE"), index=True, nullable=False
    )
    slot: Mapped[str] = mapped_column(sa.String(2), nullable=False)
    name: Mapped[str] = mapped_column(sa.Text, nullable=False)
    adult: Mapped[bool] = mapped_column(sa.Boolean, nullable=False)
    guardian_name: Mapped[str | None] = mapped_column(sa.Text)
    processing: Mapped[bool] = mapped_column(sa.Boolean, nullable=False)
    training: Mapped[bool] = mapped_column(sa.Boolean, nullable=False)
    given_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("users.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = _created()


class Player(Base):
    __tablename__ = "players"
    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(sa.Text, nullable=False)
    owner_user_id: Mapped[uuid.UUID | None] = mapped_column(sa.Uuid)  # coach / creator
    created_at: Mapped[datetime] = _created()
    # 0002: the player's own account, when they have one
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("users.id", ondelete="SET NULL"), index=True
    )


class MatchPlayer(Base):
    __tablename__ = "match_players"
    __table_args__ = (
        sa.CheckConstraint(f"slot IN {SLOTS}", name="ck_match_players_slot"),
        sa.UniqueConstraint("match_id", "player_id", name="uq_match_players_player"),
    )
    match_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("matches.id", ondelete="CASCADE"), primary_key=True
    )
    slot: Mapped[str] = mapped_column(sa.String(2), primary_key=True)
    player_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("players.id"), nullable=False)
    track_ids: Mapped[list[int]] = mapped_column(IntList, default=list, nullable=False)
    # 0002: this player's stats in this match (history / trends)
    stats: Mapped[dict[str, Any] | None] = mapped_column(Json)


class RallyRow(Base):
    __tablename__ = "rallies"
    __table_args__ = (
        sa.CheckConstraint("end_frame >= start_frame", name="ck_rallies_frames"),
        sa.CheckConstraint(f"serving_team IN {TEAMS}", name="ck_rallies_serving_team"),
        sa.CheckConstraint(f"winner_team IN {TEAMS}", name="ck_rallies_winner_team"),
    )
    id: Mapped[uuid.UUID] = _uuid_pk()
    match_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("matches.id", ondelete="CASCADE"), index=True, nullable=False
    )
    start_frame: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    end_frame: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    serving_team: Mapped[str | None] = mapped_column(sa.String(1))
    winner_team: Mapped[str | None] = mapped_column(sa.String(1))
    end_reason: Mapped[str | None] = mapped_column(sa.Text)
    # 0002
    rally_index: Mapped[int | None] = mapped_column(sa.Integer)
    landing_x: Mapped[float | None] = mapped_column(sa.Float)
    landing_y: Mapped[float | None] = mapped_column(sa.Float)
    uncertain: Mapped[bool] = mapped_column(sa.Boolean, server_default=sa.false(), nullable=False)
    fault: Mapped[str | None] = mapped_column(sa.Text)


class TouchRow(Base):
    __tablename__ = "touches"
    __table_args__ = (sa.CheckConstraint(f"player_slot IN {SLOTS}", name="ck_touches_slot"),)
    id: Mapped[uuid.UUID] = _uuid_pk()
    rally_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("rallies.id", ondelete="CASCADE"), index=True, nullable=False
    )
    frame: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    player_slot: Mapped[str | None] = mapped_column(sa.String(2))
    body_part: Mapped[str | None] = mapped_column(sa.Text)
    type: Mapped[str | None] = mapped_column(sa.Text)
    court_x: Mapped[float | None] = mapped_column(sa.Float)
    court_y: Mapped[float | None] = mapped_column(sa.Float)
    confidence: Mapped[float | None] = mapped_column(sa.Float)
    # 0002
    touch_key: Mapped[str | None] = mapped_column(sa.Text)  # "<rally>-<index>" in the pipeline
    corrected: Mapped[bool] = mapped_column(sa.Boolean, server_default=sa.false(), nullable=False)
    body_part_low_confidence: Mapped[bool] = mapped_column(
        sa.Boolean, server_default=sa.false(), nullable=False
    )


class InsightRow(Base):
    __tablename__ = "insights"
    id: Mapped[uuid.UUID] = _uuid_pk()
    match_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("matches.id", ondelete="CASCADE"), index=True, nullable=False
    )
    player_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("players.id"))
    rule_id: Mapped[str] = mapped_column(sa.Text, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(Json, default=dict, nullable=False)
    text: Mapped[str | None] = mapped_column(sa.Text)
    clip_uris: Mapped[list[str]] = mapped_column(TextList, default=list, nullable=False)


class Correction(Base):
    """A user correction of a touch; also saved as a training label (active learning).
    0002: survives re-processing (touch FK SET NULL; match, frame and touch key kept)."""

    __tablename__ = "corrections"
    id: Mapped[uuid.UUID] = _uuid_pk()
    touch_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("touches.id", ondelete="SET NULL"), index=True
    )
    field: Mapped[str] = mapped_column(sa.Text, nullable=False)
    old_value: Mapped[Any] = mapped_column(Json)
    new_value: Mapped[Any] = mapped_column(Json)
    user_id: Mapped[uuid.UUID | None] = mapped_column(sa.Uuid)
    created_at: Mapped[datetime] = _created()
    match_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("matches.id", ondelete="CASCADE"), index=True
    )
    frame: Mapped[int | None] = mapped_column(sa.Integer)
    touch_key: Mapped[str | None] = mapped_column(sa.Text)
