"""Players tracking after detection, on synthetic boxes from a known camera."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from footvision.config import PipelineConfig
from footvision.players.detect import FrameDetections
from footvision.players.tracking import OneEuro, SmoothParams, _best_assignment, smooth
from footvision.stages.players import (
    read_players_parquet,
    track_players,
    write_players_parquet,
)
from tests import synth

EVERY = 2


def _paths(n_frames: int) -> dict[str, list[tuple[float, float] | None]]:
    """Four players moving slowly: A on the near half, B on the far half."""
    t = np.arange(n_frames) / synth.FPS
    out: dict[str, list[tuple[float, float] | None]] = {}
    for name, (x0, y0) in {
        "a1": (2.5, 3.0),
        "a2": (6.0, 4.5),
        "b1": (2.5, 13.0),
        "b2": (6.0, 12.0),
    }.items():
        out[name] = [(x0 + 0.5 * math.sin(0.7 * ti), y0 + 0.4 * math.cos(0.5 * ti)) for ti in t]
    return out


def _detections(
    paths: dict[str, list[tuple[float, float] | None]],
    extra: list[tuple[int, float, float]] = (),  # type: ignore[assignment]
) -> list[FrameDetections]:
    cam = synth.camera()
    n = len(next(iter(paths.values())))
    dets = []
    for f in range(0, n, EVERY):
        boxes = [synth.person_box(cam, *p[f]) for p in paths.values() if p[f] is not None]
        boxes += [synth.person_box(cam, x, y) for ef, x, y in extra if ef == f]
        conf = np.full(len(boxes), 0.9)
        dets.append(FrameDetections(f, np.array(boxes, dtype=np.float64).reshape(-1, 4), conf))
    return dets


def _slot_at(res_players, frame: int, near: tuple[float, float]) -> str:  # type: ignore[no-untyped-def]
    rows = res_players[res_players["frame"] == frame]
    d = np.hypot(rows["sx"] - near[0], rows["sy"] - near[1])
    return str(rows.iloc[int(np.argmin(d.to_numpy()))]["player_id"])


def test_four_players_get_stable_slots_and_bystander_is_other(config: PipelineConfig) -> None:
    n = 600
    paths = _paths(n)
    # A spectator 4 m outside the sideline the whole time.
    extra = [(f, -4.0, 6.0) for f in range(0, n, EVERY)]
    res = track_players(
        _detections(paths, extra), synth.mapper(), synth.S, synth.FPS, config.players
    )
    p = res.players
    assert set(p["player_id"]) == {"A1", "A2", "B1", "B2"}
    assert (p.groupby("player_id")["track_id"].nunique() == 1).all()
    near = p[p["team"] == "A"]
    far = p[p["team"] == "B"]
    assert (near["sy"] < synth.S).all() and (far["sy"] > synth.S).all()
    # Every frame is present (interpolated between detections) and positions are accurate.
    # (ByteTrack confirms a track on its second detection, hence 2 * EVERY.)
    assert p.groupby("player_id")["frame"].nunique().min() >= n - 2 * EVERY
    for name, slot_team in (("a1", "A"), ("b2", "B")):
        x, y = paths[name][300]
        assert _slot_at(p, 300, (x, y))[0] == slot_team
        row = p[(p["frame"] == 300) & (p["player_id"] == _slot_at(p, 300, (x, y)))].iloc[0]
        assert math.dist((row["sx"], row["sy"]), (x, y)) < 0.10
    assert len(res.others) == n // EVERY  # the spectator, every detection frame
    assert p["speed"].max() < 2.0


def test_position_reid_links_a_track_lost_for_1_5_s(config: PipelineConfig) -> None:
    n = 900
    paths = _paths(n)
    # B1 hidden (e.g. behind the net post) from 4.0 s to 5.5 s: ByteTrack drops the track.
    for f in range(240, 330):
        paths["b1"][f] = None
    res = track_players(_detections(paths), synth.mapper(), synth.S, synth.FPS, config.players)
    p = res.players
    x, y = paths["b1"][200]  # type: ignore[misc]
    before = _slot_at(p, 200, (x, y))
    x, y = paths["b1"][400]  # type: ignore[misc]
    after = _slot_at(p, 400, (x, y))
    assert before == after
    assert p[p["player_id"] == before]["track_id"].nunique() == 2
    assert any(e["how"] == "reid" for e in res.links.events)
    assert not p["reid_uncertain"].any()


def test_fifth_person_on_court_is_dropped(config: PipelineConfig) -> None:
    n = 600
    paths = _paths(n)
    # A child crossing the near half for 2 s: shorter than the players' tracks.
    extra = [(f, 1.0 + (f - 100) * 0.01, 1.0) for f in range(100, 220, EVERY)]
    res = track_players(
        _detections(paths, extra), synth.mapper(), synth.S, synth.FPS, config.players
    )
    assert res.players["player_id"].nunique() == 4
    assert len(res.dropped_tracks) == 1
    assert len(res.others) == len(extra) - 1  # its unconfirmed first detection is not blurred


def test_parquet_roundtrip(tmp_path: Path, config: PipelineConfig) -> None:
    res = track_players(
        _detections(_paths(120)), synth.mapper(), synth.S, synth.FPS, config.players
    )
    path = write_players_parquet(res.players, tmp_path / "players.parquet")
    back = read_players_parquet(path)
    assert len(back) == len(res.players)
    np.testing.assert_allclose(back["cx"], res.players["sx"])
    assert back["keypoints"].isna().all()


def test_jump_is_rejected() -> None:
    import pandas as pd

    frames = np.arange(0, 60)
    x = np.full(60, 3.0)
    x[30] = 9.0  # 6 m in 1/60 s: impossible
    df = pd.DataFrame(
        {"frame": frames, "player_id": "A1", "cx": x, "cy": np.full(60, 3.0), "track_id": 1}
    )
    out, rejected = smooth(df, SmoothParams(60.0, 10.0, 30, 1.0, 0.05, 1.0))
    assert rejected == 1
    assert 30 not in set(out["frame"])
    assert out["speed"].max() < 1e-6


def test_one_euro_converges_and_lags_little() -> None:
    f = OneEuro(1.0, 0.05, 1.0)
    for _ in range(200):
        y = f(np.array([1.0, 2.0]), 1 / 60)
    np.testing.assert_allclose(y, [1.0, 2.0], atol=1e-6)


@pytest.mark.parametrize(
    ("cost", "expected"),
    [
        ([[1.0, 0.2], [0.3, 1.0]], {(0, 1), (1, 0)}),
        ([[0.5, math.inf], [0.4, math.inf]], {(1, 0)}),
        ([[math.inf]], set()),
    ],
)
def test_best_assignment(cost: list[list[float]], expected: set[tuple[int, int]]) -> None:
    assert set(_best_assignment(np.array(cost))) == expected


@pytest.mark.parametrize("people", [False, True])
def test_no_players_on_court(tmp_path: Path, config: PipelineConfig, people: bool) -> None:
    """An empty video (or only bystanders far off court) gives empty, writable tables."""
    extra = [(f, 20.0, 5.0) for f in range(0, 60, EVERY)] if people else []
    dets = _detections({"none": [None] * 60}, extra)
    res = track_players(dets, synth.mapper(), synth.S, synth.FPS, config.players)
    assert res.players.empty
    assert len(res.others) == (30 if people else 0)
    back = read_players_parquet(write_players_parquet(res.players, tmp_path / "p.parquet"))
    assert back.empty and {"cx", "cy", "player_id"} <= set(back.columns)
