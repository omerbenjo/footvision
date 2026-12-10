"""Rally / touches / players metrics and the eval harness on a synthetic run."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from footvision.cli import app
from footvision.evaluation.events import (
    court_errors,
    id_switches,
    interval_iou,
    match_frames,
    rally_metrics,
    touch_counts,
)


def test_interval_iou_and_rally_metrics() -> None:
    assert interval_iou((0, 9), (0, 9)) == 1.0
    assert interval_iou((0, 9), (5, 14)) == pytest.approx(5 / 15)
    assert interval_iou((0, 9), (10, 19)) == 0.0
    m = rally_metrics([(0, 99), (200, 299), (400, 499)], [(0, 99), (210, 299)])
    assert m["mean_iou"] == pytest.approx((1 + 0.9 + 0) / 3, abs=1e-4)
    assert m["missed"] == 1


def test_match_frames_is_one_to_one() -> None:
    import numpy as np

    pairs = match_frames(np.array([10, 12]), np.array([11, 30]), tol=3)
    assert len(pairs) == 1  # 11 can match only one of 10/12
    assert match_frames(np.array([10]), np.array([14]), tol=3) == []


def test_touch_counts() -> None:
    gt = pd.DataFrame({"frame": [10, 50, 90, 130], "player": ["A1", "B1", "B2", "B1"],
                       "body_part": ["foot", "chest", "foot", "head"],
                       "type": ["serve", "reception", "set", "attack"]})  # fmt: skip
    pred = pd.DataFrame({"frame": [12, 49, 95, 131, 200], "player": ["A1", "B2", "B2", "B1", "A2"],
                         "body_part": ["foot", "chest", "foot", "shoulder", "foot"],
                         "type": ["serve", "reception", "set", "attack", "defense"]})  # fmt: skip
    j = touch_counts(gt, pred).to_json()
    assert j["counts"]["tp"] == 3 and j["counts"]["fp"] == 2 and j["counts"]["fn"] == 1
    assert j["attribution_acc"] == pytest.approx(2 / 3, abs=1e-4)  # 49 -> B2 is wrong
    assert j["body_part_acc"] == pytest.approx(2 / 3, abs=1e-4)  # head vs shoulder
    assert j["f1"] == pytest.approx(2 * 0.6 * 0.75 / 1.35, abs=1e-4)


def _boxes(frames: range, ids: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([
        {"frame": f, "player_id": pid, "x1": x, "y1": 100.0, "x2": x + 40, "y2": 200.0}
        for f in frames for pid, x in ids.items()
    ])  # fmt: skip


def test_id_switches() -> None:
    gt = _boxes(range(0, 20), {"p": 0.0, "q": 100.0})
    pred = pd.concat([
        _boxes(range(0, 10), {"A1": 2.0, "A2": 101.0}),
        _boxes(range(10, 20), {"A2": 2.0, "A1": 101.0}),  # swap at frame 10
    ])  # fmt: skip
    r = id_switches(gt, pred, [(0, 19)])
    assert r["id_switches"] == 2 and r["switches_per_rally"] == 2.0 and r["recall"] == 1.0
    # a rally boundary between the halves resets memory: no switch counted
    assert id_switches(gt, pred, [(0, 9), (10, 19)])["id_switches"] == 0


def test_court_errors() -> None:
    pts = pd.DataFrame({"frame": [0, 0], "x_px": [0.0, 10.0], "y_px": [0.0, 0.0],
                        "x_m": [0.0, 1.0], "y_m": [0.0, 0.3]})  # fmt: skip
    e = court_errors(pts, lambda f, p: (p[0] / 10, p[1] / 10))
    assert e["n"] == 2 and e["mean_m"] == pytest.approx(0.15) and e["max_m"] == pytest.approx(0.3)


def test_eval_cli_on_synthetic_run(tmp_path: Path) -> None:
    from footvision.stages.players import write_players_parquet

    run = tmp_path / "run"
    (run / "rally").mkdir(parents=True)
    (run / "touches").mkdir()
    (run / "rally" / "rallies.json").write_text(
        json.dumps({"rallies": [{"start_frame": 0, "end_frame": 19}]})
    )
    events = {"rallies": [{"touches": [
        {"frame": 5, "player": "A1", "body_part": "foot", "type": "serve"}]}]}  # fmt: skip
    (run / "touches" / "match_events.json").write_text(json.dumps(events))
    pred = _boxes(range(0, 20), {"A1": 2.0}).assign(
        sx=1.0, sy=1.0, speed=0.0, team="A", track_id=1, conf=0.9, interpolated=False,
        reid_uncertain=False)  # fmt: skip
    write_players_parquet(pred, run / "players" / "players.parquet")
    ann = tmp_path / "ann"
    ann.mkdir()
    (ann / "r.csv").write_text("rally_id,start_frame,end_frame\n0,0,19\n")
    (ann / "t.csv").write_text("frame,player,body_part,type\n6,A1,foot,serve\n")
    _boxes(range(0, 20), {"p": 0.0}).to_csv(ann / "p.csv", index=False)
    manifest = tmp_path / "m.yaml"
    manifest.write_text(
        f"version: 1\nvideos:\n  - id: s\n    run_dir: {run}\n    rallies: {ann / 'r.csv'}\n"
        f"    touches: {ann / 't.csv'}\n    players: {ann / 'p.csv'}\n"
    )
    runner = CliRunner()
    for name, key, value in (
        ("rally", "mean_iou", 1.0),
        ("touches", "f1", 1.0),
        ("players", "switches_per_rally", 0.0),
    ):
        r = runner.invoke(app, ["eval", name, "--manifest", str(manifest),
                                "--results-dir", str(tmp_path / "res")])  # fmt: skip
        assert r.exit_code == 0, r.output
        overall = json.loads(r.output[: r.output.rindex("results:")])["overall"]
        assert overall[key] == value
    stored = json.loads(next((tmp_path / "res").glob("*.json")).read_text())
    assert {"rally", "touches", "players"} <= set(stored)
