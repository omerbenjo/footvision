"""users, consents, processing state, history stats, review fields

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-08
"""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision = "0002"
down_revision = "0001"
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


def _user_fk(name: str) -> sa.Column:  # type: ignore[type-arg]
    return sa.Column(name, pg.UUID(as_uuid=True), sa.ForeignKey("users.id", ondelete="SET NULL"))


MATCH_COLUMNS: tuple[tuple[str, Any, dict[str, Any]], ...] = (
    ("video_size", sa.BigInteger(), {}),
    ("upload_id", sa.Text(), {}),
    ("video_deleted_at", sa.DateTime(timezone=True), {}),
    ("retention_days", sa.Integer(), {"server_default": "30", "nullable": False}),
    ("training_consent", sa.Boolean(), {"server_default": sa.false(), "nullable": False}),
    ("low_reliability", sa.Boolean(), {"server_default": sa.false(), "nullable": False}),
    ("progress", pg.JSONB(), {"server_default": "{}", "nullable": False}),
    ("error", sa.Text(), {}),
    ("player_assignment", pg.JSONB(), {}),
    ("players_summary", pg.JSONB(), {}),
    ("report_prefix", sa.Text(), {}),
    ("degraded", sa.Text(), {}),
    ("video_id", sa.Text(), {}),
)


def upgrade() -> None:
    op.create_table(
        "users",
        _id(),
        sa.Column("email", sa.Text(), nullable=False, unique=True),
        sa.Column("display_name", sa.Text()),
        sa.Column("role", sa.Text(), server_default="player", nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False, unique=True),
        _created(),
        sa.CheckConstraint("role IN ('player', 'coach', 'admin')", name="ck_users_role"),
    )
    op.add_column("matches", _user_fk("owner_user_id"))
    op.create_index("ix_matches_owner_user_id", "matches", ["owner_user_id"])
    for name, type_, kw in MATCH_COLUMNS:
        op.add_column("matches", sa.Column(name, type_, **kw))
    op.create_table(
        "consents",
        _id(),
        sa.Column(
            "match_id",
            pg.UUID(as_uuid=True),
            sa.ForeignKey("matches.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("slot", sa.String(2), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("adult", sa.Boolean(), nullable=False),
        sa.Column("guardian_name", sa.Text()),
        sa.Column("processing", sa.Boolean(), nullable=False),
        sa.Column("training", sa.Boolean(), nullable=False),
        _user_fk("given_by_user_id"),
        _created(),
        sa.CheckConstraint("slot IN ('A1', 'A2', 'B1', 'B2')", name="ck_consents_slot"),
        sa.UniqueConstraint("match_id", "slot", name="uq_consents_slot"),
    )
    op.create_index("ix_consents_match_id", "consents", ["match_id"])
    op.add_column("players", _user_fk("user_id"))
    op.create_index("ix_players_user_id", "players", ["user_id"])
    op.add_column("match_players", sa.Column("stats", pg.JSONB()))
    op.add_column("rallies", sa.Column("rally_index", sa.Integer()))
    op.add_column("rallies", sa.Column("landing_x", sa.Float()))
    op.add_column("rallies", sa.Column("landing_y", sa.Float()))
    op.add_column(
        "rallies", sa.Column("uncertain", sa.Boolean(), server_default=sa.false(), nullable=False)
    )
    op.add_column("rallies", sa.Column("fault", sa.Text()))
    op.add_column("touches", sa.Column("touch_key", sa.Text()))
    op.add_column(
        "touches", sa.Column("corrected", sa.Boolean(), server_default=sa.false(), nullable=False)
    )
    op.add_column(
        "touches",
        sa.Column(
            "body_part_low_confidence", sa.Boolean(), server_default=sa.false(), nullable=False
        ),
    )
    # corrections are training labels: keep them when touches are replaced by a re-run
    op.drop_constraint("corrections_touch_id_fkey", "corrections", type_="foreignkey")
    op.alter_column("corrections", "touch_id", nullable=True)
    op.create_foreign_key(
        "corrections_touch_id_fkey",
        "corrections",
        "touches",
        ["touch_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.add_column(
        "corrections",
        sa.Column(
            "match_id", pg.UUID(as_uuid=True), sa.ForeignKey("matches.id", ondelete="CASCADE")
        ),
    )
    op.create_index("ix_corrections_match_id", "corrections", ["match_id"])
    op.add_column("corrections", sa.Column("frame", sa.Integer()))
    op.add_column("corrections", sa.Column("touch_key", sa.Text()))


def downgrade() -> None:
    op.drop_column("corrections", "touch_key")
    op.drop_column("corrections", "frame")
    op.drop_index("ix_corrections_match_id", "corrections")
    op.drop_column("corrections", "match_id")
    op.execute("DELETE FROM corrections WHERE touch_id IS NULL")
    op.drop_constraint("corrections_touch_id_fkey", "corrections", type_="foreignkey")
    op.alter_column("corrections", "touch_id", nullable=False)
    op.create_foreign_key(
        "corrections_touch_id_fkey",
        "corrections",
        "touches",
        ["touch_id"],
        ["id"],
        ondelete="CASCADE",
    )
    for col in ("body_part_low_confidence", "corrected", "touch_key"):
        op.drop_column("touches", col)
    for col in ("fault", "uncertain", "landing_y", "landing_x", "rally_index"):
        op.drop_column("rallies", col)
    op.drop_column("match_players", "stats")
    op.drop_index("ix_players_user_id", "players")
    op.drop_column("players", "user_id")
    op.drop_table("consents")
    for name, _, _ in reversed(MATCH_COLUMNS):
        op.drop_column("matches", name)
    op.drop_index("ix_matches_owner_user_id", "matches")
    op.drop_column("matches", "owner_user_id")
    op.drop_table("users")
