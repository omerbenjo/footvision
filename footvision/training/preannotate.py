"""Pre-annotation: the current model's ball track as a TrackNet CSV (`Frame,Visibility,X,Y`),
for annotators to correct instead of labelling from scratch (spec Phase 1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def ball_to_tracknet(ball: pd.DataFrame, start: int = 0, stop: int | None = None) -> pd.DataFrame:
    """Rows for frames [start, stop), renumbered from 0. Interpolated or outlier points are
    exported as not visible: the annotator should confirm them."""
    df = ball[(ball["frame"] >= start) & ((ball["frame"] < stop) if stop is not None else True)]
    keep = df["visible"] & ~df["interpolated"] & ~df["outlier"]
    keep &= df["x_px"].notna() & df["y_px"].notna()
    return pd.DataFrame(
        {
            "Frame": (df["frame"] - start).astype(np.int64).to_numpy(),
            "Visibility": keep.astype(int).to_numpy(),
            "X": np.where(keep, df["x_px"].fillna(0).round().astype(int), 0),
            "Y": np.where(keep, df["y_px"].fillna(0).round().astype(int), 0),
        }
    )


def write_tracknet_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
