from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from footvision.evaluation.ball import (
    BallCounts,
    count_frames,
    load_tracknet_csv,
    metrics,
    scaled_tolerance,
)
from footvision.evaluation.harness import eval_ball
from footvision.evaluation.manifest import (
    EvalManifest,
    LeakedTestVideoError,
    assert_not_in_test_set,
    load_manifest,
)


def _gt(vis: list[int], xs: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "frame": np.arange(len(vis)),
            "visible": np.array(vis, bool),
            "x": xs,
            "y": [0.0] * len(vis),
        }
    )


def _pred(vis: list[bool], xs: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"frame": np.arange(len(vis)), "visible": vis, "x_px": xs, "y_px": [0.0] * len(vis)}
    )


def test_counts_each_case() -> None:
    gt = _gt([1, 1, 0, 1, 0], [100, 100, 0, 100, 0])
    pred = _pred([True, True, True, False, False], [105, 120, 50, np.nan, np.nan])
    assert count_frames(gt, pred, 10.0) == BallCounts(tp=1, fp1=1, fp2=1, fn=1, tn=1)


def test_tolerance_boundary_inclusive() -> None:
    gt = _gt([1], [100])
    assert count_frames(gt, _pred([True], [110]), 10.0).tp == 1
    assert count_frames(gt, _pred([True], [110.01]), 10.0).fp1 == 1


def test_missing_prediction_rows_are_not_visible() -> None:
    gt = _gt([1, 0], [100, 0])
    c = count_frames(gt, _pred([], []), 10.0)
    assert (c.fn, c.tn) == (1, 1)


def test_metrics_formulas() -> None:
    m = metrics(BallCounts(tp=8, fp1=1, fp2=1, fn=2, tn=3))
    assert m.precision == pytest.approx(0.8)
    assert m.recall == pytest.approx(0.8)
    assert m.f1 == pytest.approx(0.8)
    assert m.accuracy == pytest.approx(11 / 15)
    assert metrics(BallCounts()).f1 == 0.0


def test_scaled_tolerance() -> None:
    assert scaled_tolerance(1080) == 10.0
    assert scaled_tolerance(720) == pytest.approx(6.667, abs=1e-3)
    assert scaled_tolerance(2160) == 20.0


def test_csv_schemes(tmp_path: Path) -> None:
    p = tmp_path / "a.csv"
    p.write_text("Frame,Visibility,X,Y\n0,1,10,20\n1,0,0,0\n2,2,0,0\n")
    with pytest.raises(ValueError, match="0/1"):
        load_tracknet_csv(p)
    bvv = load_tracknet_csv(p, "bvv")
    assert bvv["visible"].tolist() == [True, False]  # 1 visible, 2 not visible
    p.write_text("Frame,Visibility,X,Y\n0,1,10,20\n1,0,0,0\n")
    assert load_tracknet_csv(p)["visible"].tolist() == [True, False]
    p.write_text("Frame,Vis,X,Y\n")
    with pytest.raises(ValueError, match="missing"):
        load_tracknet_csv(p)


def test_harness_on_fixture(tmp_path: Path) -> None:
    res = eval_ball(Path("tests/fixtures/eval/manifest.yaml"), "pvtest", tmp_path)
    assert res["overall"]["counts"] == {"tp": 12, "fp1": 2, "fp2": 1, "fn": 3, "tn": 2}
    assert res["overall"]["f1"] == pytest.approx(0.8)
    stored = json.loads((tmp_path / "pvtest.json").read_text())
    assert stored["ball"]["pipeline_version"] == "pvtest"


def test_repo_manifest_is_valid() -> None:
    assert isinstance(load_manifest(Path("eval/manifest.yaml")), EvalManifest)


def test_test_set_guard(tmp_path: Path) -> None:
    v = tmp_path / "match.mp4"
    v.write_bytes(b"x")
    m = EvalManifest.model_validate({"videos": [{"id": "t1", "video": str(v)}]})
    with pytest.raises(LeakedTestVideoError):
        assert_not_in_test_set(v, m, tmp_path)
    assert_not_in_test_set(tmp_path / "other.mp4", m, tmp_path)
