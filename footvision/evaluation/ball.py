"""Ball-tracking metrics against TrackNet-format annotations (`Frame,Visibility,X,Y`).

Per annotated frame, following the TrackNetV3 evaluation protocol:

* TP  — GT visible, prediction visible, distance <= tolerance
* FP1 — GT visible, prediction visible, distance  > tolerance
* FP2 — GT not visible, prediction visible
* FN  — GT visible, prediction not visible
* TN  — both not visible

precision = TP / (TP + FP1 + FP2), recall = TP / (TP + FN), F1 = harmonic mean.
Tolerance is 10 px at 1080p, scaled linearly with the video height.
Frames without a prediction row count as "prediction not visible"; predicted frames that
are not annotated are ignored.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

BASE_TOLERANCE_PX = 10.0
REF_HEIGHT = 1080

VisibilityScheme = Literal["tracknet", "bvv"]


@dataclass(frozen=True)
class BallCounts:
    tp: int = 0
    fp1: int = 0
    fp2: int = 0
    fn: int = 0
    tn: int = 0

    def __add__(self, other: BallCounts) -> BallCounts:
        return BallCounts(
            self.tp + other.tp,
            self.fp1 + other.fp1,
            self.fp2 + other.fp2,
            self.fn + other.fn,
            self.tn + other.tn,
        )

    @property
    def total(self) -> int:
        return self.tp + self.fp1 + self.fp2 + self.fn + self.tn


@dataclass(frozen=True)
class BallMetrics:
    precision: float
    recall: float
    f1: float
    accuracy: float
    counts: BallCounts

    def to_json(self) -> dict[str, object]:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "accuracy": round(self.accuracy, 4),
            "counts": asdict(self.counts),
        }


def scaled_tolerance(height: int, base_px: float = BASE_TOLERANCE_PX) -> float:
    return base_px * height / REF_HEIGHT


def load_tracknet_csv(path: Path, scheme: VisibilityScheme = "tracknet") -> pd.DataFrame:
    """Return columns frame, visible, x, y.

    `tracknet`: Visibility 1 = visible, 0 = not visible (the spec's annotation format).
    `bvv`: upstream annotation tool — 1 = visible, 2 = not visible, 0 = unlabeled (dropped).
    """
    raw = pd.read_csv(path, comment="#")
    raw.columns = [c.strip() for c in raw.columns]
    missing = {"Frame", "Visibility", "X", "Y"} - set(raw.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    vis = raw["Visibility"].astype(int)
    if scheme == "bvv":
        raw = raw[vis != 0]
        vis = raw["Visibility"].astype(int)
    elif not vis.isin([0, 1]).all():
        raise ValueError(f"{path}: Visibility must be 0/1 for the tracknet scheme")
    return pd.DataFrame(
        {
            "frame": raw["Frame"].astype(np.int64).to_numpy(),
            "visible": (vis == 1).to_numpy(),
            "x": raw["X"].astype(float).to_numpy(),
            "y": raw["Y"].astype(float).to_numpy(),
        }
    )


def count_frames(gt: pd.DataFrame, pred: pd.DataFrame, tolerance_px: float) -> BallCounts:
    """`gt`: frame, visible, x, y. `pred`: frame, visible, x_px, y_px."""
    if gt["frame"].duplicated().any():
        raise ValueError("duplicate frames in ground truth")
    merged = gt.merge(
        pred[["frame", "visible", "x_px", "y_px"]].rename(columns={"visible": "pred_visible"}),
        on="frame",
        how="left",
    )
    pv = merged["pred_visible"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    gv = merged["visible"].astype(bool).to_numpy()
    dist = np.hypot(
        merged["x_px"].to_numpy(dtype=float) - merged["x"].to_numpy(dtype=float),
        merged["y_px"].to_numpy(dtype=float) - merged["y"].to_numpy(dtype=float),
    )
    close = np.nan_to_num(dist, nan=np.inf) <= tolerance_px
    return BallCounts(
        tp=int((gv & pv & close).sum()),
        fp1=int((gv & pv & ~close).sum()),
        fp2=int((~gv & pv).sum()),
        fn=int((gv & ~pv).sum()),
        tn=int((~gv & ~pv).sum()),
    )


def _ratio(num: int, den: int) -> float:
    return num / den if den else 0.0


def metrics(counts: BallCounts) -> BallMetrics:
    p = _ratio(counts.tp, counts.tp + counts.fp1 + counts.fp2)
    r = _ratio(counts.tp, counts.tp + counts.fn)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    acc = _ratio(counts.tp + counts.tn, counts.total)
    return BallMetrics(precision=p, recall=r, f1=f1, accuracy=acc, counts=counts)
