"""Data model (spec "מודל נתונים"). Schema only; no business logic in Phase 0.

`pipeline_version` on matches lets old matches be re-processed when a model improves and
results be compared across versions.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SLOTS = ("A1", "A2", "B1", "B2")
TEAMS = ("A", "B")


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")
    )


def _created() -> Mapped[datetime]:
    return mapped_column(sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False)


class Base(DeclarativeBase):
    pass


class Match(Base):
    __tablename__ = "matches"
    id: Mapped[uuid.UUID] = _uuid_pk()
    recorded_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    location: Mapped[str | None] = mapped_column(sa.Text)
    video_uri: Mapped[str | None] = mapped_column(sa.Text)
    fps: Mapped[float | None] = mapped_column(sa.Float)
    calibration: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(sa.Text, server_default="created", nullable=False)
    pipeline_version: Mapped[str | None] = mapped_column(sa.Text)
    created_at: Mapped[datetime] = _created()


class Player(Base):
    __tablename__ = "players"
    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(sa.Text, nullable=False)
    owner_user_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    created_at: Mapped[datetime] = _created()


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
    track_ids: Mapped[list[int]] = mapped_column(
        ARRAY(sa.Integer), server_default="{}", nullable=False
    )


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


class InsightRow(Base):
    __tablename__ = "insights"
    id: Mapped[uuid.UUID] = _uuid_pk()
    match_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("matches.id", ondelete="CASCADE"), index=True, nullable=False
    )
    player_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("players.id"))
    rule_id: Mapped[str] = mapped_column(sa.Text, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default="{}", nullable=False)
    text: Mapped[str | None] = mapped_column(sa.Text)
    clip_uris: Mapped[list[str]] = mapped_column(
        ARRAY(sa.Text), server_default="{}", nullable=False
    )


class Correction(Base):
    """A user correction of a touch; also saved as a training label (active learning)."""

    __tablename__ = "corrections"
    id: Mapped[uuid.UUID] = _uuid_pk()
    touch_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("touches.id", ondelete="CASCADE"), index=True, nullable=False
    )
    field: Mapped[str] = mapped_column(sa.Text, nullable=False)
    old_value: Mapped[Any] = mapped_column(JSONB)
    new_value: Mapped[Any] = mapped_column(JSONB)
    user_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    created_at: Mapped[datetime] = _created()
