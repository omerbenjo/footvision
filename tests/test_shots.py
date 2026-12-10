from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from footvision.broadcast.points import Point, Segment
from footvision.broadcast.shots import (
    NO_MAIN,
    ShotClassifier,
    apply_shots,
    blocked_cv_errors,
    live_mask,
    load_labels,
    point_stretches,
    stretches,
)
from footvision.broadcast.transitions import Wipe
from footvision.config import BroadcastConfig

CFG = BroadcastConfig()


def test_load_labels(tmp_path: Path) -> None:
    f = tmp_path / "l.txt"
    f.write_text("# head\n0-8 O\n12 M  # one\n20-22 M 1\n", encoding="utf-8")
    assert load_labels(f) == {0: False, 4: False, 8: False, 12: True, 20: True, 21: True, 22: True}
    f.write_text("3 X\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad label"):
        load_labels(f)


def test_classifier_fit_save_load(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 6))
    y = x[:, 2] + 0.5 * x[:, 4] > 0
    clf = ShotClassifier.fit(x, list(y), l2=1e-3, iters=100)
    assert ((clf.prob(x) > 0.5) == y).mean() > 0.97
    clf.save(tmp_path / "c.npz")
    again = ShotClassifier.load(tmp_path / "c.npz")
    np.testing.assert_allclose(again.prob(x), clf.prob(x))
    labelled = {t: bool(y[t]) for t in range(0, 200, 2)}
    assert len(blocked_cv_errors(x, labelled, folds=4, l2=1e-3, iters=100)) <= 5


def test_live_mask_drops_replays_and_wipes() -> None:
    p = [0.9] * 20
    segs = [Segment(5.5, 8.2, True), Segment(9.0, 15.0, False)]
    live = live_mask(p, segs, [Wipe(5.0, 5.5), Wipe(8.2, 8.8)], threshold=0.5)
    assert list(np.flatnonzero(~live)) == [5, 6, 7, 8]
    assert not live_mask([0.2, 0.7], [], [], 0.5)[0]


def test_stretches_bridge_gaps_and_drop_short() -> None:
    live = [1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1]
    assert stretches([bool(v) for v in live], max_gap=2, min_len=3) == [(0, 7), (10, 14)]
    assert stretches([bool(v) for v in live], max_gap=0, min_len=2) == [(0, 3), (5, 7), (10, 12)]


def _point(change: float, start: float | None = None, end: float = 0.0, note: str = "") -> Point:
    return Point(1, 1, (0, 0), (1, 0), 0, change, start, end or change, note)


def test_point_stretches_clip_to_score_changes() -> None:
    points = [_point(10.4), _point(30.0)]
    runs = [(2, 6), (8, 14), (20, 25), (31, 35)]
    assert point_stretches(points, runs) == [[(2, 6), (8, 11)], [(11, 14), (20, 25)]]


def test_apply_shots_moves_window_to_longest_live_stretch() -> None:
    # point 1: rally 2-12 s, replay 14-20 s, pre-serve 21-24 s, board changes at 24.5 s
    # point 2: no main-camera footage before its change at 40 s
    wipes = [Wipe(13.5, 14.0), Wipe(20.0, 20.5)]
    p1 = _point(24.5, 21.0, 24.5, "rally window unclear: check")
    report = {"points": [asdict(p1), asdict(_point(40.0, 25.0, 40.0))],
              "wipes": [asdict(w) for w in wipes]}  # fmt: skip
    p_main = [0.1] * 2 + [0.9] * 10 + [0.1] * 2 + [0.9] * 6 + [0.1] + [0.9] * 4 + [0.1] * 20
    out = apply_shots(report, p_main, CFG)
    first, second = out["points"]
    assert (first["rally_start_s"], first["rally_end_s"]) == (2.0, 12.0)
    assert first["live"] == [(2, 12), (21, 25)]
    assert first["note"] == ""
    assert (second["rally_start_s"], second["live"], second["note"]) == (25.0, [], NO_MAIN)
    assert second["note_he"].startswith("אין צילום")
    assert out["flagged"] == 1
