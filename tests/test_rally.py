from __future__ import annotations

import numpy as np

from footvision.stages.rally import segment_rallies

FPS = 60.0


def _track(n: int, segments: list[tuple[int, int]]) -> dict[str, list]:  # type: ignore[type-arg]
    vis = np.zeros(n, dtype=bool)
    for a, b in segments:
        vis[a:b] = True
    t = np.arange(n)
    x = 300 + 15.0 * (t % 200)  # always moving while visible
    y = 500 + 100 * np.sin(t / 10)
    return {
        "frames": t.tolist(),
        "visible": vis.tolist(),
        "x": x.tolist(),
        "y": y.tolist(),
        "conf": np.where(vis, 0.9, 0.0).tolist(),
    }


def test_two_rallies_separated_by_dead_time() -> None:
    n = 60 * 40
    tr = _track(n, [(300, 900), (1500, 2100)])  # two 10 s rallies, 10 s apart
    rallies, diag = segment_rallies(**tr, fps=FPS, width=1920, height=1080, dead_after_lost_s=2.0)
    assert len(rallies) == 2
    assert abs(rallies[0]["start_frame"] - 300) <= 10
    assert abs(rallies[0]["end_frame"] - 900) <= 10
    assert abs(rallies[1]["start_frame"] - 1500) <= 10
    assert diag["accepted"] > 0


def test_short_burst_is_not_a_rally() -> None:
    tr = _track(60 * 20, [(300, 360)])  # 1 s of ball: below min rally duration
    rallies, _ = segment_rallies(**tr, fps=FPS, width=1920, height=1080, dead_after_lost_s=2.0)
    assert rallies == []
