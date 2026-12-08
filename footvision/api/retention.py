"""Retention (spec privacy): the source video is deleted after `retention_days` (default 30);
processed data (events, stats, report, clips) is kept. Run daily: `footvision api purge-videos`.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import sqlalchemy as sa
from sqlalchemy.orm import Session

from footvision.api.db import Match
from footvision.api.storage import Storage

log = logging.getLogger(__name__)


def expired(m: Match, now: datetime) -> bool:
    created = m.created_at if m.created_at.tzinfo else m.created_at.replace(tzinfo=UTC)
    return created + timedelta(days=m.retention_days) <= now


def purge_expired_videos(
    session: Session, storage: Storage, now: datetime | None = None
) -> list[str]:
    now = now or datetime.now(UTC)
    purged: list[str] = []
    q = sa.select(Match).where(Match.video_uri.is_not(None), Match.video_deleted_at.is_(None))
    for m in session.scalars(q):
        if not expired(m, now) or m.status in ("processing", "previewing", "refreshing"):
            continue
        assert m.video_uri is not None
        storage.delete(m.video_uri)
        m.video_deleted_at = now
        purged.append(str(m.id))
        log.info("deleted source video of match %s (retention %d days)", m.id, m.retention_days)
    session.commit()
    return purged
