from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from footvision.api import app as app_module
from footvision.api.settings import Settings


def _ok(_: Settings) -> None:
    return None


def _down(_: Settings) -> None:
    raise ConnectionError("refused")


def test_health_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "CHECKS", {"db": _ok, "redis": _ok, "s3": _ok})
    r = TestClient(app_module.app).get("/health")
    assert r.status_code == 200
    assert r.json()["checks"] == {"db": "ok", "redis": "ok", "s3": "ok"}


def test_health_degraded_reports_each_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "CHECKS", {"db": _ok, "redis": _down, "s3": _down})
    r = TestClient(app_module.app).get("/health")
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "degraded"
    assert body["checks"]["db"] == "ok"
    assert body["checks"]["redis"].startswith("error: ConnectionError")


def test_models_cover_spec_tables() -> None:
    from footvision.api.db import Base

    assert set(Base.metadata.tables) == {
        "matches",
        "players",
        "match_players",
        "rallies",
        "touches",
        "insights",
        "corrections",
        "users",
        "consents",
    }


def test_migrations_render_offline(capsys: pytest.CaptureFixture[str]) -> None:
    """0001 + 0002 produce SQL for every model table (no database needed)."""
    from alembic import command
    from alembic.config import Config

    from footvision.api.db import Base
    from footvision.paths import project_root

    command.upgrade(Config(str(project_root() / "alembic.ini")), "head", sql=True)
    sql = capsys.readouterr().out
    for table in Base.metadata.tables:
        assert f"CREATE TABLE {table}" in sql
    for col in ("training_consent", "players_summary", "touch_key", "rally_index"):
        assert col in sql
