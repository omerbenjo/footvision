"""Product API end to end on SQLite with fake storage / queue / frame reader, plus the
worker jobs with a fake pipeline run."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")

import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from footvision.api import deps
from footvision.api.app import app
from footvision.api.auth import create_user
from footvision.api.db import Base, Correction, Match, MatchPlayer
from footvision.api.retention import purge_expired_videos
from footvision.api.session import get_session
from footvision.api.settings import Settings
from footvision.api.storage import UploadPlan, part_plan
from footvision.api.worker import WorkerEnv, preview_job, process_job, refresh_job
from footvision.config import load_pipeline_config
from footvision.pipeline.dag import RunReport
from footvision.schemas import BodyPart, MatchEvents, Rally, Touch, TouchType
from footvision.stages.base import write_json
from footvision.stages.players import write_players_parquet
from tests import synth


class FakeStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.uploads: dict[str, str] = {}

    def start_upload(self, key: str, size: int, content_type: str) -> UploadPlan:
        self.uploads[key] = "up-1"
        part, n = part_plan(size, 64 << 20)
        return UploadPlan(
            "up-1",
            part,
            [{"part_number": i, "url": f"https://s3/{key}?p={i}"} for i in range(1, n + 1)],
        )

    def complete_upload(self, key: str, upload_id: str, parts: list[dict[str, Any]]) -> None:
        assert self.uploads.pop(key) == upload_id
        self.objects[key] = b"video"

    def abort_upload(self, key: str, upload_id: str) -> None:
        self.uploads.pop(key, None)

    def presign_get(self, key: str) -> str:
        return f"https://s3/{key}?sig=x"

    def read_bytes(self, key: str) -> bytes:
        return self.objects[key]

    def download(self, key: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.objects[key])
        return dest

    def upload(self, path: Path, key: str, content_type: str | None = None) -> str:
        self.objects[key] = path.read_bytes()
        return key

    def delete(self, key: str) -> None:
        self.objects.pop(key, None)

    def delete_prefix(self, prefix: str) -> int:
        keys = [k for k in self.objects if k.startswith(prefix)]
        for k in keys:
            del self.objects[k]
        return len(keys)


class FakeQueue:
    def __init__(self) -> None:
        self.jobs: list[tuple[str, str]] = []

    def enqueue(self, kind: str, match_id: str) -> str:
        self.jobs.append((kind, match_id))
        return f"job-{len(self.jobs)}"


@pytest.fixture
def sessions() -> sessionmaker[Session]:
    engine = sa.create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=sa.pool.StaticPool
    )
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


@pytest.fixture
def env(sessions: sessionmaker[Session]) -> Iterator[dict[str, Any]]:
    storage, queue = FakeStorage(), FakeQueue()

    def session() -> Iterator[Session]:
        with sessions() as s:
            yield s

    frame = np.full((synth.H, synth.W, 3), 120, np.uint8)
    app.dependency_overrides.update(
        {
            get_session: session,
            deps.get_storage: lambda: storage,
            deps.get_queue: lambda: queue,
            deps.get_frame_reader: lambda: lambda url, i: frame,
        }
    )
    with sessions() as s:
        _, admin_token = create_user(s, "admin@x", "admin")
        owner, owner_token = create_user(s, "owner@x", "player")
        _, other_token = create_user(s, "other@x", "player")
        s.commit()
    yield {
        "client": TestClient(app),
        "storage": storage,
        "queue": queue,
        "sessions": sessions,
        "admin": {"Authorization": f"Bearer {admin_token}"},
        "owner": {"Authorization": f"Bearer {owner_token}"},
        "other": {"Authorization": f"Bearer {other_token}"},
        "owner_id": owner.id,
    }
    app.dependency_overrides.clear()


def _players(**over: Any) -> list[dict[str, Any]]:
    out = [
        {"slot": s, "name": n, "consent": True, "adult": True, "training_consent": True}
        for s, n in zip(("A1", "A2", "B1", "B2"), ("Dana", "Noa", "Yoni", "Gal"), strict=True)
    ]
    out[0].update(over)
    return out


def _create(env: dict[str, Any]) -> str:
    c = env["client"]
    r = c.post(
        "/matches",
        headers=env["owner"],
        json={
            "filename": "game.mp4",
            "size_bytes": 200 << 20,
            "location": "Frishman",
            "players": _players(),
        },
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert len(body["upload"]["parts"]) == 4  # 200 MiB / 64 MiB parts
    mid = body["match_id"]
    parts = [
        {"part_number": p["part_number"], "etag": f"e{p['part_number']}"}
        for p in body["upload"]["parts"]
    ]
    r = c.post(f"/matches/{mid}/upload/complete", headers=env["owner"], json={"parts": parts})
    assert r.status_code == 200 and r.json()["status"] == "uploaded"
    return str(mid)


def _clicks(confirm: bool) -> dict[str, Any]:
    cal = synth.calibration()
    return {
        "corners_px": cal.corners_px,
        "net_top_px": cal.net_top_px,
        "size_m": synth.S,
        "image_size": [synth.W, synth.H],
        "confirm": confirm,
    }


def test_auth_and_consent_rules(env: dict[str, Any]) -> None:
    c = env["client"]
    assert c.get("/me").status_code == 401
    assert c.get("/me", headers={"Authorization": "Bearer nope"}).status_code == 401
    base = {"filename": "g.mp4", "size_bytes": 10}
    r = c.post("/matches", headers=env["owner"], json={**base, "players": _players(consent=False)})
    assert r.status_code == 422 and "consent" in r.text
    r = c.post("/matches", headers=env["owner"], json={**base, "players": _players(adult=False)})
    assert r.status_code == 422 and "parent" in r.text
    minor = _players(adult=False, guardian_name="Mom", guardian_consent=True)
    r = c.post("/matches", headers=env["owner"], json={**base, "players": minor})
    assert r.status_code == 201
    r = c.post(
        "/matches", headers=env["owner"], json={**base, "filename": "g.avi", "players": _players()}
    )
    assert r.status_code == 422
    # only admins create users
    assert c.post("/users", headers=env["owner"], json={"email": "c@x"}).status_code == 403
    r = c.post("/users", headers=env["admin"], json={"email": "coach@x", "role": "coach"})
    assert r.status_code == 201 and r.json()["token"]


def test_full_flow(env: dict[str, Any], tmp_path: Path) -> None:
    c, queue, storage = env["client"], env["queue"], env["storage"]
    mid = _create(env)
    # other users cannot see it
    assert c.get(f"/matches/{mid}/status", headers=env["other"]).status_code == 404
    assert [m["id"] for m in c.get("/matches", headers=env["owner"]).json()] == [mid]

    r = c.get(f"/matches/{mid}/frame", headers=env["owner"])
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"

    r = c.post(f"/matches/{mid}/calibration", headers=env["owner"], json=_clicks(False))
    assert r.status_code == 200 and r.json()["net_check"]["ok"] and not r.json()["saved"]
    assert r.json()["overlay_png_base64"]
    assert queue.jobs == []
    bad = _clicks(True)
    bad["net_top_px"] = [[10.0, 10.0], [20.0, 10.0]]
    assert c.post(f"/matches/{mid}/calibration", headers=env["owner"], json=bad).status_code == 422
    r = c.post(f"/matches/{mid}/calibration", headers=env["owner"], json=_clicks(True))
    assert r.json()["saved"] and queue.jobs == [("preview", mid)]
    assert c.get(f"/matches/{mid}/players/preview", headers=env["owner"]).status_code == 409

    wenv = _worker_env(env, tmp_path)
    preview_job(mid, wenv)
    r = c.get(f"/matches/{mid}/players/preview", headers=env["owner"])
    assert r.status_code == 200, r.text
    prev = r.json()
    assert set(prev["slots"]) == {"A1", "A2", "B1", "B2"} and prev["names"]["A1"] == "Dana"
    assert prev["slots"]["A1"]["image_url"].startswith("https://s3/")
    assert prev["needs_recalibration_from"] == 120 and prev["low_reliability"]
    st = c.get(f"/matches/{mid}/status", headers=env["owner"]).json()
    assert st["needs_recalibration_from"] == 120

    # the crops detected as A1/A2 are really team B (Yoni, Gal), and vice versa
    assign = {
        "A1": {"name": "Yoni", "slot": "B1"},
        "A2": {"name": "Gal", "slot": "B2"},
        "B1": {"name": "Dana", "slot": "A1"},
        "B2": {"name": "Noa", "slot": "A2"},
    }
    r = c.put(f"/matches/{mid}/players", headers=env["owner"], json={"slots": assign})
    assert r.status_code == 200 and r.json()["status"] == "ready"
    r = c.post(f"/matches/{mid}/process", headers=env["owner"])
    assert r.status_code == 202 and queue.jobs[-1] == ("process", mid)
    assert c.post(f"/matches/{mid}/process", headers=env["owner"]).status_code == 409

    process_job(mid, wenv)
    st = c.get(f"/matches/{mid}/status", headers=env["owner"]).json()
    assert st["status"] == "done" and st["degraded"] is None
    assert st["progress"]["insights"]["state"] == "done"

    events = c.get(f"/matches/{mid}/events", headers=env["owner"]).json()
    assert len(events["rallies"]) == 2
    touch = events["rallies"][0]["touches"][0]
    assert touch["player"] == "A1"

    report = c.get(f"/matches/{mid}/report", headers=env["owner"]).json()
    assert report["insights"][0]["clips"][0]["url"].startswith("https://s3/matches/")
    assert report["html_url"].endswith("report.html?sig=x")

    # review: correct the touch -> correction row (training label) + refresh job
    r = c.patch(
        f"/touches/{touch['id']}", headers=env["owner"], json={"body_part": "head", "player": "A1"}
    )
    assert r.status_code == 200 and r.json()["touch"]["corrected"]
    assert queue.jobs[-1] == ("refresh", mid)
    with env["sessions"]() as s:
        rows = s.scalars(sa.select(Correction)).all()
        assert [(x.field, x.old_value, x.new_value) for x in rows] == [
            ("body_part", "foot", "head")
        ]
    refresh_job(mid, wenv)
    run_dir = next((tmp_path / "work" / "outputs").iterdir())
    corr = json.loads((run_dir / "manual" / "touch_corrections.json").read_text())
    assert corr == {"0-1": {"player": "A1", "body_part": "head", "type": "serve"}}

    # history: the player assigned to A1 sees this match
    with env["sessions"]() as s:
        a1 = s.scalar(sa.select(MatchPlayer).where(MatchPlayer.slot == "A1"))
        assert a1 is not None and a1.stats is not None
        pid = a1.player_id
    h = c.get(f"/players/{pid}/history", headers=env["owner"]).json()
    assert h["name"] == "Dana" and len(h["matches"]) == 1
    assert c.get(f"/players/{pid}/history", headers=env["other"]).status_code == 404

    # re-processing keeps the correction label even though touches are replaced
    process_job(mid, wenv)
    with env["sessions"]() as s:
        assert s.scalar(sa.select(sa.func.count()).select_from(Correction)) == 1
        assert s.scalar(sa.select(Correction.touch_key)) == "0-1"

    # erasure
    assert c.delete(f"/matches/{mid}", headers=env["other"]).status_code == 404
    assert c.delete(f"/matches/{mid}", headers=env["owner"]).status_code == 204
    assert not [k for k in storage.objects if k.startswith(f"matches/{mid}/")]


def test_degraded_report_when_late_stage_fails(env: dict[str, Any], tmp_path: Path) -> None:
    c = env["client"]
    mid = _create(env)
    c.post(f"/matches/{mid}/calibration", headers=env["owner"], json=_clicks(True))
    wenv = _worker_env(env, tmp_path, fail_insights=True)
    preview_job(mid, wenv)
    assign = {
        s: {"name": n, "slot": s}
        for s, n in zip(("A1", "A2", "B1", "B2"), ("Dana", "Noa", "Yoni", "Gal"), strict=True)
    }
    c.put(f"/matches/{mid}/players", headers=env["owner"], json={"slots": assign})
    c.post(f"/matches/{mid}/process", headers=env["owner"])
    process_job(mid, wenv)
    st = c.get(f"/matches/{mid}/status", headers=env["owner"]).json()
    assert st["status"] == "done" and st["degraded"] == "touches"
    report = c.get(f"/matches/{mid}/report", headers=env["owner"]).json()
    assert report["insights"] == [] and report["summary"]["rallies"] == 2
    events = c.get(f"/matches/{mid}/events", headers=env["owner"]).json()
    assert [len(r["touches"]) for r in events["rallies"]] == [0, 0]


def test_retention_purges_only_the_video(env: dict[str, Any]) -> None:
    mid = _create(env)
    storage = env["storage"]
    key = f"matches/{mid}/source.mp4"
    assert key in storage.objects
    with env["sessions"]() as s:
        assert purge_expired_videos(s, storage, datetime.now(UTC)) == []
        assert purge_expired_videos(s, storage, datetime.now(UTC) + timedelta(days=31)) == [mid]
        m = s.get(Match, uuid.UUID(mid))
        assert m is not None and m.video_deleted_at is not None
    assert key not in storage.objects


def test_part_plan_limits() -> None:
    assert part_plan(1, 64 << 20) == (64 << 20, 1)
    part, n = part_plan(1 << 40, 64 << 20)  # 1 TiB: parts grow to stay within 10,000
    assert n <= 10_000 and part * n >= 1 << 40


# ----------------------------------------------------------------------------- fake pipeline
PROBE = {
    "path": "v.mp4",
    "width": synth.W,
    "height": synth.H,
    "rotation": 0,
    "fps": 25.0,
    "avg_frame_rate": "25/1",
    "r_frame_rate": "25/1",
    "n_frames": 300,
    "duration_s": 12.0,
    "codec": "h264",
    "pix_fmt": "yuv420p",
    "low_reliability": True,
    "reasons": ["fps 25 < 50"],
}


def _worker_env(env: dict[str, Any], tmp: Path, fail_insights: bool = False) -> WorkerEnv:
    s = Settings(work_dir=tmp / "work")
    return WorkerEnv(
        s, env["sessions"], env["storage"], load_pipeline_config(), [], run=_fake_run(fail_insights)
    )


def _events(video_id: str) -> MatchEvents:
    def rally(i: int) -> Rally:
        f0 = 100 * i
        return Rally(
            rally_id=i,
            start_frame=f0,
            end_frame=f0 + 80,
            serving_team="A",
            winner_team="A",
            end_reason="ball_in",
            landing_xy=(4.0, 13.0),
            touches=[
                Touch(
                    frame=f0 + 5,
                    player="A1",
                    type=TouchType.SERVE,
                    body_part=BodyPart.FOOT,
                    touch_id=f"{i}-1",
                )
            ],
        )

    return MatchEvents(
        video_id=video_id, pipeline_version="t", fps=25.0, rallies=[rally(0), rally(1)]
    )


def _fake_run(fail_insights: bool) -> Any:
    def run(
        stages: Any,
        ref: Any,
        cfg: Any,
        run_dir: Path,
        pv: str,
        *,
        targets: list[str],
        options: Any,
        on_event: Any,
    ) -> RunReport:
        target = targets[0]
        if target == "players":
            write_json(
                run_dir / "probe" / "probe.json",
                PROBE,
            )
            write_json(run_dir / "motion" / "motion.json", {"needs_recalibration_from": 120})
            (run_dir / "players" / "previews").mkdir(parents=True, exist_ok=True)
            slots = {}
            for slot in ("A1", "A2", "B1", "B2"):
                (run_dir / "players" / "previews" / f"{slot}.jpg").write_bytes(b"jpg")
                slots[slot] = {"team": slot[0], "track_ids": [1], "frames": 10}
            write_json(
                run_dir / "players" / "players.json",
                {"slots": slots, "previews": {s: f"previews/{s}.jpg" for s in slots}},
            )
            on_event("players", "done", 1.0)
        elif target == "rally":
            write_json(
                run_dir / "rally" / "rallies.json",
                {"rallies": [r.model_dump(mode="json") for r in _events(ref.video_id).rallies]},
            )
            rows = [
                {
                    "frame": f,
                    "player_id": s,
                    "team": s[0],
                    "x1": 0.0,
                    "y1": 0.0,
                    "x2": 1.0,
                    "y2": 2.0,
                    "sx": x,
                    "sy": y,
                    "speed": 0.0,
                    "track_id": 1,
                    "conf": 0.9,
                    "interpolated": False,
                    "reid_uncertain": False,
                }
                for f in range(0, 300, 5)
                for s, (x, y) in synth.STANDARD_PLAYERS.items()
            ]
            write_players_parquet(pd.DataFrame(rows), run_dir / "players" / "players.parquet")
            on_event("rally", "done", 1.0)
        elif target == "insights":
            if fail_insights:
                on_event("touches", "failed", 0.5)
                raise RuntimeError("pose weights missing")
            from footvision.corrections import apply_corrections, load_corrections

            ev = apply_corrections(_events(ref.video_id), load_corrections(run_dir))
            write_json(run_dir / "stats" / "match_events.named.json", ev.model_dump(mode="json"))
            slot_stats = {"touches": 1, "serves": {"win_pct": 100.0}, "heatmap": {"x": 1}}
            write_json(
                run_dir / "stats" / "stats.json",
                {"players": dict.fromkeys(("A1", "A2", "B1", "B2"), slot_stats)},
            )
            out = run_dir / "insights"
            (out / "clips").mkdir(parents=True, exist_ok=True)
            (out / "clips" / "i0_r0.mp4").write_bytes(b"mp4")
            ins = [
                {
                    "id": "i0",
                    "rule_id": "serve_efficiency",
                    "subject": "A1",
                    "title": "t",
                    "text": "x",
                    "facts": {},
                    "score": 0.9,
                    "rallies": [0],
                    "clips": [{"rally_id": 0, "path": "clips/i0_r0.mp4"}],
                }
            ]
            write_json(out / "insights.json", {"insights": ins, "wording": {}})
            write_json(out / "report.json", {"insights": ins})
            (out / "report.html").write_text("<html></html>")
            on_event("insights", "done", 1.0)
        return RunReport(ref.video_id, pv)

    return run
