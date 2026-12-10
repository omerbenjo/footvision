"""Bearer-token users and per-user permissions (spec security).

* A player sees matches they play in (a `players` row linked to their account).
* A coach sees matches of the players they own (`players.owner_user_id`).
* The uploader sees the matches they uploaded. An admin sees everything.

Tokens are random 256-bit strings shown once at creation; only their sha256 is stored.
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from typing import Annotated

import sqlalchemy as sa
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from footvision.api.db import Match, MatchPlayer, Player, User
from footvision.api.session import SessionDep

bearer = HTTPBearer(auto_error=False)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_user(
    session: Session, email: str, role: str = "player", display_name: str | None = None
) -> tuple[User, str]:
    token = secrets.token_urlsafe(32)
    user = User(email=email, role=role, display_name=display_name, token_hash=hash_token(token))
    session.add(user)
    session.flush()
    return user, token


def current_user(
    session: SessionDep,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> User:
    if creds is None or creds.scheme.lower() != "bearer":
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token")
    user = session.scalar(sa.select(User).where(User.token_hash == hash_token(creds.credentials)))
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid token")
    return user


UserDep = Annotated[User, Depends(current_user)]


def visible_matches(user: User) -> sa.Select[tuple[uuid.UUID]]:
    """Ids of the matches `user` may see."""
    if user.role == "admin":
        return sa.select(Match.id)
    linked = (
        sa.select(MatchPlayer.match_id)
        .join(Player, Player.id == MatchPlayer.player_id)
        .where(sa.or_(Player.user_id == user.id, Player.owner_user_id == user.id))
    )
    own = sa.select(Match.id).where(Match.owner_user_id == user.id)
    return sa.select(sa.union(own, linked).subquery().c[0])


def get_match(session: Session, user: User, match_id: uuid.UUID, write: bool = False) -> Match:
    """The match, if visible (404 otherwise, so ids don't leak). Writes need ownership."""
    m = session.get(Match, match_id)
    allowed = sa.select(Match.id).where(Match.id == match_id, Match.id.in_(visible_matches(user)))
    if m is None or session.scalar(allowed) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "match not found")
    if write and user.role != "admin" and m.owner_user_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "only the uploader can change this match")
    return m


def visible_player(session: Session, user: User, player_id: uuid.UUID) -> Player:
    p = session.get(Player, player_id)
    if p is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "player not found")
    in_visible_match = (
        sa.select(MatchPlayer.match_id)
        .where(MatchPlayer.player_id == player_id, MatchPlayer.match_id.in_(visible_matches(user)))
        .limit(1)
    )
    ok = (
        user.role == "admin"
        or user.id in (p.user_id, p.owner_user_id)
        or session.scalar(in_visible_match) is not None
    )
    if not ok:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "player not found")
    return p
