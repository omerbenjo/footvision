"""initial schema: matches, players, match_players, rallies, touches, insights, corrections

Revision ID: 0001
Revises:
Create Date: 2026-12-08
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def _id() -> sa.Column:  # type: ignore[type-arg]
    return sa.Column(
        "id", pg.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")
    )


def _created() -> sa.Column:  # type: ignore[type-arg]
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def upgrade() -> None:
    op.create_table(
        "matches",
        _id(),
        sa.Column("recorded_at", sa.DateTime(timezone=True)),
        sa.Column("location", sa.Text()),
        sa.Column("video_uri", sa.Text()),
        sa.Column("fps", sa.Float()),
        sa.Column("calibration", pg.JSONB()),
        sa.Column("status", sa.Text(), server_default="created", nullable=False),
        sa.Column("pipeline_version", sa.Text()),
        _created(),
    )
    op.create_table(
        "players",
        _id(),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("owner_user_id", pg.UUID(as_uuid=True)),
        _created(),
    )
    op.create_table(
        "match_players",
        sa.Column(
            "match_id",
            pg.UUID(as_uuid=True),
            sa.ForeignKey("matches.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("slot", sa.String(2), primary_key=True),
        sa.Column("player_id", pg.UUID(as_uuid=True), sa.ForeignKey("players.id"), nullable=False),
        sa.Column("track_ids", pg.ARRAY(sa.Integer()), server_default="{}", nullable=False),
        sa.CheckConstraint("slot IN ('A1', 'A2', 'B1', 'B2')", name="ck_match_players_slot"),
        sa.UniqueConstraint("match_id", "player_id", name="uq_match_players_player"),
    )
    op.create_table(
        "rallies",
        _id(),
        sa.Column(
            "match_id",
            pg.UUID(as_uuid=True),
            sa.ForeignKey("matches.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("start_frame", sa.Integer(), nullable=False),
        sa.Column("end_frame", sa.Integer(), nullable=False),
        sa.Column("serving_team", sa.String(1)),
        sa.Column("winner_team", sa.String(1)),
        sa.Column("end_reason", sa.Text()),
        sa.CheckConstraint("end_frame >= start_frame", name="ck_rallies_frames"),
        sa.CheckConstraint("serving_team IN ('A', 'B')", name="ck_rallies_serving_team"),
        sa.CheckConstraint("winner_team IN ('A', 'B')", name="ck_rallies_winner_team"),
    )
    op.create_index("ix_rallies_match_id", "rallies", ["match_id"])
    op.create_table(
        "touches",
        _id(),
        sa.Column(
            "rally_id",
            pg.UUID(as_uuid=True),
            sa.ForeignKey("rallies.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("frame", sa.Integer(), nullable=False),
        sa.Column("player_slot", sa.String(2)),
        sa.Column("body_part", sa.Text()),
        sa.Column("type", sa.Text()),
        sa.Column("court_x", sa.Float()),
        sa.Column("court_y", sa.Float()),
        sa.Column("confidence", sa.Float()),
        sa.CheckConstraint("player_slot IN ('A1', 'A2', 'B1', 'B2')", name="ck_touches_slot"),
    )
    op.create_index("ix_touches_rally_id", "touches", ["rally_id"])
    op.create_table(
        "insights",
        _id(),
        sa.Column(
            "match_id",
            pg.UUID(as_uuid=True),
            sa.ForeignKey("matches.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("player_id", pg.UUID(as_uuid=True), sa.ForeignKey("players.id")),
        sa.Column("rule_id", sa.Text(), nullable=False),
        sa.Column("payload", pg.JSONB(), server_default="{}", nullable=False),
        sa.Column("text", sa.Text()),
        sa.Column("clip_uris", pg.ARRAY(sa.Text()), server_default="{}", nullable=False),
    )
    op.create_index("ix_insights_match_id", "insights", ["match_id"])
    op.create_table(
        "corrections",
        _id(),
        sa.Column(
            "touch_id",
            pg.UUID(as_uuid=True),
            sa.ForeignKey("touches.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("field", sa.Text(), nullable=False),
        sa.Column("old_value", pg.JSONB()),
        sa.Column("new_value", pg.JSONB()),
        sa.Column("user_id", pg.UUID(as_uuid=True)),
        _created(),
    )
    op.create_index("ix_corrections_touch_id", "corrections", ["touch_id"])


def downgrade() -> None:
    for table in (
        "corrections",
        "insights",
        "touches",
        "rallies",
        "match_players",
        "players",
        "matches",
    ):
        op.drop_table(table)
