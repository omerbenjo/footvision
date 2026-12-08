"""Event metrics (spec "Success metrics and evaluation"): rally IoU, touches F1 (+-3 frames),
attribution and body-part accuracy, ID switches per rally, court mapping error.

Annotation files (small CSVs, committed under `eval/annotations/`):

* rallies  `rally_id,start_frame,end_frame`
* touches  `frame,player,body_part,type` (player A1..B2, body_part foot|chest|head|shoulder|thigh)
* players  `frame,player_id,x1,y1,x2,y2` (one row per visible player box; ids are any labels
  that stay fixed per person through the video)
* court_points `frame,x_px,y_px,x_m,y_m` (known marks on the sand, court metres)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

TOUCH_TOL_FRAMES = 3
ID_IOU_MIN = 0.5


def _read_csv(path: Path, cols: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)} (need {cols})")
    return df


def load_rallies_csv(path: Path) -> list[tuple[int, int]]:
    df = _read_csv(path, ["start_frame", "end_frame"])
    return [(int(a), int(b)) for a, b in zip(df["start_frame"], df["end_frame"], strict=True)]


def load_touches_csv(path: Path) -> pd.DataFrame:
    df = _read_csv(path, ["frame", "player", "body_part", "type"])
    for c in ("player", "body_part", "type"):
        df[c] = df[c].astype(str).str.strip()
    df["body_part"] = df["body_part"].str.lower()
    df["type"] = df["type"].str.lower()
    return df.sort_values("frame").reset_index(drop=True)


def load_players_csv(path: Path) -> pd.DataFrame:
    return _read_csv(path, ["frame", "player_id", "x1", "y1", "x2", "y2"])


def load_court_points_csv(path: Path) -> pd.DataFrame:
    return _read_csv(path, ["frame", "x_px", "y_px", "x_m", "y_m"])


# ------------------------------------------------------------------------------ rallies
def interval_iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = min(a[1], b[1]) - max(a[0], b[0]) + 1
    if inter <= 0:
        return 0.0
    union = max(a[1], b[1]) - min(a[0], b[0]) + 1
    return inter / union


def rally_metrics(gt: list[tuple[int, int]], pred: list[tuple[int, int]]) -> dict[str, Any]:
    """Mean IoU over GT rallies, each matched to its best-overlapping prediction (0 if none)."""
    ious = [max((interval_iou(g, p) for p in pred), default=0.0) for g in gt]
    return {
        "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
        "n_gt": len(gt),
        "n_pred": len(pred),
        "missed": sum(i == 0.0 for i in ious),
    }


# ------------------------------------------------------------------------------ touches
@dataclass
class TouchCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    player_ok: int = 0
    body_ok: int = 0
    type_ok: int = 0

    def __add__(self, o: TouchCounts) -> TouchCounts:
        return TouchCounts(**{k: v + getattr(o, k) for k, v in self.__dict__.items()})

    def to_json(self) -> dict[str, Any]:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0

        def acc(k: int) -> float | None:
            return round(k / self.tp, 4) if self.tp else None

        return {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "attribution_acc": acc(self.player_ok),
            "body_part_acc": acc(self.body_ok),
            "type_acc": acc(self.type_ok),
            "counts": dict(self.__dict__),
        }


def match_frames(gt: np.ndarray, pred: np.ndarray, tol: int) -> list[tuple[int, int]]:
    """Optimal one-to-one matching of frame numbers with |gt - pred| <= tol."""
    if len(gt) == 0 or len(pred) == 0:
        return []
    cost = np.abs(gt[:, None].astype(np.int64) - pred[None, :].astype(np.int64)).astype(float)
    big = 1e6
    cost[cost > tol] = big
    rows, cols = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(rows, cols, strict=True) if cost[i, j] < big]


def touch_counts(gt: pd.DataFrame, pred: pd.DataFrame, tol: int = TOUCH_TOL_FRAMES) -> TouchCounts:
    pairs = match_frames(gt["frame"].to_numpy(), pred["frame"].to_numpy(), tol)
    c = TouchCounts(tp=len(pairs), fp=len(pred) - len(pairs), fn=len(gt) - len(pairs))
    for i, j in pairs:
        g, p = gt.iloc[i], pred.iloc[j]
        c.player_ok += int(g["player"] == p["player"])
        c.body_ok += int(g["body_part"] == p["body_part"])
        c.type_ok += int(g["type"] == p["type"])
    return c


def touches_from_events(events: dict[str, Any]) -> pd.DataFrame:
    rows = [
        {k: t[k] for k in ("frame", "player", "body_part", "type")}
        for r in events["rallies"]
        for t in r["touches"]
    ]
    return pd.DataFrame(rows, columns=["frame", "player", "body_part", "type"])


# ------------------------------------------------------------------------------ players
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between (n,4) and (m,4) x1y1x2y2 boxes."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def id_switches(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    rallies: list[tuple[int, int]],
    iou_min: float = ID_IOU_MIN,
) -> dict[str, Any]:
    """CLEAR-MOT style ID switches inside rallies: a GT person whose matched predicted
    `player_id` changes from one matched frame to the next. Memory resets at each rally."""
    cols = ["x1", "y1", "x2", "y2"]
    gt_by = {int(g["frame"].iloc[0]): g for _, g in gt.groupby("frame")}
    pred_by = {int(g["frame"].iloc[0]): g for _, g in pred.groupby("frame")}
    switches = matched = gt_boxes = 0
    for a, b in rallies:
        last: dict[str, str] = {}
        for f in range(a, b + 1):
            g = gt_by.get(f)
            if g is None:
                continue
            gt_boxes += len(g)
            p = pred_by.get(f)
            if p is None or p.empty:
                continue
            iou = box_iou(g[cols].to_numpy(float), p[cols].to_numpy(float))
            rows, cs = linear_sum_assignment(-iou)
            for i, j in zip(rows, cs, strict=True):
                if iou[i, j] < iou_min:
                    continue
                matched += 1
                gid, pid = str(g["player_id"].iloc[i]), str(p["player_id"].iloc[j])
                if gid in last and last[gid] != pid:
                    switches += 1
                last[gid] = pid
    return {
        "id_switches": switches,
        "rallies": len(rallies),
        "switches_per_rally": round(switches / len(rallies), 4) if rallies else None,
        "gt_boxes": gt_boxes,
        "matched_boxes": matched,
        "recall": round(matched / gt_boxes, 4) if gt_boxes else None,
    }


def court_errors(
    points: pd.DataFrame, to_court: Callable[[int, tuple[float, float]], tuple[float, float]]
) -> dict[str, Any]:
    """Distance (m) between mapped image points and their known court positions."""
    frames = points["frame"].to_numpy(np.int64)
    px = points[["x_px", "y_px"]].to_numpy(np.float64)
    truth = points[["x_m", "y_m"]].to_numpy(np.float64)
    errs = [
        float(np.hypot(*(np.asarray(to_court(int(f), (float(p[0]), float(p[1])))) - t)))
        for f, p, t in zip(frames, px, truth, strict=True)
    ]
    if not errs:
        return {"n": 0, "mean_m": None, "p90_m": None, "max_m": None}
    return {
        "n": len(errs),
        "mean_m": round(float(np.mean(errs)), 4),
        "p90_m": round(float(np.percentile(errs, 90)), 4),
        "max_m": round(float(np.max(errs)), 4),
    }
