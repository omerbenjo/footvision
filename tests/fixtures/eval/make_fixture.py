"""Regenerate the tiny ball-eval fixture: `uv run python tests/fixtures/eval/make_fixture.py`.

20 annotated frames at 1080p with a hand-designed outcome:
TP 12 (within 10 px), FP1 2 (visible but 25 px off), FP2 1 (ball predicted, none in GT),
FN 3 (GT visible, nothing predicted), TN 2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from footvision.stages.ball import FilteredTrack, build_frame, write_ball_parquet

HERE = Path(__file__).parent
N = 20


def main() -> None:
    gt_vis = np.ones(N, dtype=int)
    gt_vis[[17, 18, 19]] = 0  # frames 17-19: no ball in GT
    gx = 400.0 + 20 * np.arange(N)
    gy = 600.0 - 10 * np.arange(N)
    gt = pd.DataFrame({"Frame": np.arange(N), "Visibility": gt_vis, "X": gx, "Y": gy})
    gt.loc[gt.Visibility == 0, ["X", "Y"]] = 0
    gt.to_csv(HERE / "ball_gt.csv", index=False)

    pvis = np.ones(N, dtype=bool)
    px, py = gx + 3.0, gy - 4.0  # 5 px error -> TP
    px[[12, 13]] += 25.0  # FP1
    pvis[[14, 15, 16]] = False  # FN
    pvis[[18, 19]] = False  # TN (17 stays predicted -> FP2)
    px[~pvis] = np.nan
    py[~pvis] = np.nan
    track = FilteredTrack(
        visible=pvis,
        x=px,
        y=py,
        vx=np.full(N, np.nan),
        vy=np.full(N, np.nan),
        outlier=np.zeros(N, dtype=bool),
    )
    write_ball_parquet(build_frame(np.where(pvis, 0.9, np.nan), track), HERE / "ball_pred.parquet")


if __name__ == "__main__":
    main()
