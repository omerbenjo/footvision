"""Player tracking after detection (spec "Players" steps 2-5).

Pure functions over pandas tables so every step is unit-testable without a model:

1. `split_on_court`   court filter: foot point (bbox bottom-centre) through H, inside the
                      court plus `court_margin_m`; everything else is a bystander.
2. `bytetrack`        ByteTrack (`trackers`, Apache-2.0) on the on-court detections.
3. `select_tracks`    keep at most `max_per_side` concurrent tracks per side of the net,
                      longest tracks first (spec: "the 4 longest tracks").
4. `assign_slots`     link tracks into the four slots A1 A2 B1 B2 by position re-ID
                      (Hungarian on court distance when several tracks start together).
5. `densify`          linear interpolation between detections of the same track.
6. `smooth`           One-Euro filter on foot positions, speed, jump rejection.

Court frame: origin at the near-left corner, y along the court, net at y = S
(`footvision.court`). Side "near" is y < S (camera side), "far" is y >= S.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import permutations
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from footvision.court import CourtMapper, inside_court
from footvision.players.detect import FloatArray, FrameDetections

SLOTS = ("A1", "A2", "B1", "B2")
TEAM_SLOTS = {"A": ("A1", "A2"), "B": ("B1", "B2")}
NEAR, FAR = "near", "far"

DET_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "conf"]


def side_of(court_y: float | NDArray[np.float64], size_m: float) -> Any:
    return np.where(np.asarray(court_y) < size_m, NEAR, FAR)


# ----------------------------------------------------------------------------- 1. court filter
def detections_frame(dets: Sequence[FrameDetections]) -> pd.DataFrame:
    rows = [
        (d.frame, *box, c)
        for d in dets
        for box, c in zip(d.xyxy.tolist(), d.conf.tolist(), strict=True)
    ]
    df = pd.DataFrame(rows, columns=DET_COLUMNS)
    return df.astype({"frame": "int64"})


def add_court_xy(df: pd.DataFrame, mapper: CourtMapper) -> pd.DataFrame:
    """Foot point (bbox bottom-centre) in pixels and in court metres."""
    df = df.copy()
    df["foot_x"] = (df["x1"] + df["x2"]) / 2.0
    df["foot_y"] = df["y2"]
    xy = mapper.to_court(
        df["frame"].to_numpy(np.int64), df[["foot_x", "foot_y"]].to_numpy(np.float64)
    )
    df["cx"] = xy[:, 0] if len(df) else []
    df["cy"] = xy[:, 1] if len(df) else []
    return df


def split_on_court(
    df: pd.DataFrame, size_m: float, margin_m: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(on-court detections, bystanders). Needs `cx`, `cy` from `add_court_xy`."""
    ok = inside_court(df[["cx", "cy"]].to_numpy(np.float64), size_m, margin_m)
    return df[ok].reset_index(drop=True), df[~ok].reset_index(drop=True)


# ----------------------------------------------------------------------------- 2. ByteTrack
@dataclass(frozen=True)
class TrackerParams:
    det_fps: float  # detections per second (fps / det_every_frames)
    lost_s: float
    activation_conf: float
    high_conf: float


def bytetrack(on_court: pd.DataFrame, params: TrackerParams) -> pd.DataFrame:
    """Run ByteTrack frame by frame; returns the tracked rows with a `track_id` column."""
    import supervision as sv
    from trackers import ByteTrackTracker

    tracker = ByteTrackTracker(
        lost_track_buffer=max(1, round(params.lost_s * 30.0)),  # trackers counts at 30 fps
        frame_rate=params.det_fps,
        track_activation_threshold=params.activation_conf,
        high_conf_det_threshold=params.high_conf,
    )
    cols = [c for c in on_court.columns if c not in ("x1", "y1", "x2", "y2", "conf")]
    out: list[pd.DataFrame] = []
    for _, grp in on_court.groupby("frame", sort=True):
        frame = int(grp["frame"].iloc[0])
        dets = sv.Detections(
            xyxy=grp[["x1", "y1", "x2", "y2"]].to_numpy(np.float32),
            confidence=grp["conf"].to_numpy(np.float32),
            data={"row": grp.index.to_numpy()},
        )
        res = tracker.update(dets)
        ids = np.asarray(res.tracker_id)
        keep = ids >= 0
        if not keep.any():
            continue
        rows = np.asarray(res.data["row"])[keep]
        part = on_court.loc[rows, ["x1", "y1", "x2", "y2", "conf", *cols]].copy()
        part["frame"] = frame
        part["track_id"] = ids[keep].astype(np.int64)
        out.append(part)
    if not out:
        return on_court.iloc[0:0].assign(track_id=pd.Series(dtype="int64"))
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- 3. selection
def select_tracks(
    tracked: pd.DataFrame, size_m: float, max_per_side: int, max_overlap_frac: float
) -> tuple[pd.DataFrame, list[int]]:
    """Keep the longest tracks such that each side holds at most `max_per_side` at once.

    A track is accepted when, for at most `max_overlap_frac` of its rows, its side already
    has `max_per_side` accepted tracks in that frame. Returns (kept rows, dropped track ids).
    """
    if tracked.empty:
        return tracked, []
    side = side_of(tracked["cy"].to_numpy(np.float64), size_m)
    tracked = tracked.assign(side=side)
    lengths = tracked.groupby("track_id")["frame"].agg(lambda f: f.max() - f.min() + 1)
    counts = tracked.groupby("track_id").size()
    order = sorted(lengths.index, key=lambda t: (-int(counts[t]), -int(lengths[t]), int(t)))
    occupancy: dict[tuple[int, str], int] = {}
    kept: list[int] = []
    dropped: list[int] = []
    for tid in order:
        rows = tracked[tracked["track_id"] == tid]
        keys = list(zip(rows["frame"].tolist(), rows["side"].tolist(), strict=True))
        full = sum(occupancy.get(k, 0) >= max_per_side for k in keys)
        if full > max_overlap_frac * len(keys):
            dropped.append(int(tid))
            continue
        kept.append(int(tid))
        for k in keys:
            occupancy[k] = occupancy.get(k, 0) + 1
    out = tracked[tracked["track_id"].isin(kept)].drop(columns="side")
    return out.reset_index(drop=True), sorted(dropped)


# ----------------------------------------------------------------------------- 4. slots / re-ID
@dataclass(frozen=True)
class _TrackSpan:
    track_id: int
    frames: NDArray[np.int64]
    cy: FloatArray
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]

    @property
    def start(self) -> int:
        return int(self.frames[0])

    @property
    def end(self) -> int:
        return int(self.frames[-1])


@dataclass
class _Slot:
    name: str
    spans: list[_TrackSpan] = field(default_factory=list)

    @property
    def team(self) -> str:
        return self.name[0]

    @property
    def busy_until(self) -> int:
        return self.spans[-1].end if self.spans else -1

    @property
    def last_xy(self) -> tuple[float, float] | None:
        return self.spans[-1].end_xy if self.spans else None

    def last_seen(self, frame: int) -> tuple[int, float] | None:
        """(frame, court y) of the latest observation at or before `frame`."""
        for sp in reversed(self.spans):
            if sp.start <= frame:
                k = int(np.searchsorted(sp.frames, frame, side="right")) - 1
                return int(sp.frames[k]), float(sp.cy[k])
        return None


@dataclass
class SlotLinks:
    """Which track went to which slot, and how (for the review UI and diagnostics)."""

    track_slot: dict[int, str] = field(default_factory=dict)
    track_uncertain: dict[int, bool] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    unassigned: list[int] = field(default_factory=list)


def _spans(tracked: pd.DataFrame) -> list[_TrackSpan]:
    spans: list[_TrackSpan] = []
    for _, rows in tracked.sort_values("frame").groupby("track_id", sort=False):
        first, last = rows.iloc[0], rows.iloc[-1]
        spans.append(
            _TrackSpan(
                track_id=int(first["track_id"]),
                frames=rows["frame"].to_numpy(np.int64),
                cy=rows["cy"].to_numpy(np.float64),
                start_xy=(float(first["cx"]), float(first["cy"])),
                end_xy=(float(last["cx"]), float(last["cy"])),
            )
        )
    return sorted(spans, key=lambda s: (s.start, s.track_id))


def _team_sides(slots: dict[str, _Slot], frame: int, size_m: float) -> dict[str, str]:
    """Side of the net each team is on at `frame` (latest observation of either player)."""
    seen: dict[str, tuple[int, str]] = {}
    for sl in slots.values():
        obs = sl.last_seen(frame)
        if obs is not None and (sl.team not in seen or obs[0] > seen[sl.team][0]):
            seen[sl.team] = (obs[0], str(side_of(obs[1], size_m)))
    opposite = {NEAR: FAR, FAR: NEAR}
    if "A" in seen and "B" in seen:
        a, b = seen["A"], seen["B"]
        if a[1] == b[1]:  # mid side-change: trust the more recent observation
            if a[0] >= b[0]:
                return {"A": a[1], "B": opposite[a[1]]}
            return {"A": opposite[b[1]], "B": b[1]}
        return {"A": a[1], "B": b[1]}
    if "A" in seen:
        return {"A": seen["A"][1], "B": opposite[seen["A"][1]]}
    if "B" in seen:
        return {"A": opposite[seen["B"][1]], "B": seen["B"][1]}
    return {"A": NEAR, "B": FAR}  # team A = the team that starts on the camera side


def _best_assignment(cost: FloatArray) -> list[tuple[int, int]]:
    """Maximum-cardinality, then minimum-cost matching; inf = forbidden pair.

    Brute force: the matrix is at most 4 x 4 (four slots), so this is exact and cheap.
    """
    n_rows, n_cols = cost.shape
    if n_rows > n_cols:
        return [(r, c) for c, r in _best_assignment(cost.T)]
    best: list[tuple[int, int]] = []
    best_key = (1, 0.0)
    for perm in permutations(range(n_cols), n_rows):
        pairs = [(r, c) for r, c in enumerate(perm) if math.isfinite(cost[r, c])]
        key = (-len(pairs), sum(float(cost[r, c]) for r, c in pairs))
        if key < best_key:
            best, best_key = pairs, key
    return best


def assign_slots(
    tracked: pd.DataFrame,
    size_m: float,
    fps: float,
    reid_max_gap_s: float,
    reid_max_dist_m: float,
    group_s: float,
) -> SlotLinks:
    """Link tracks to A1/A2/B1/B2.

    Team A is the team that starts on the near (camera) side; a slot keeps its team when the
    teams change ends because it follows its tracks. A new track continues a free slot of
    the team on its side when that slot's track ended <= `reid_max_gap_s` before, within
    `reid_max_dist_m` (spec position re-ID). Tracks starting within `group_s` of each other
    are matched jointly (Hungarian on distance: "both players of a team vanish together").
    A track that re-IDs to nothing takes a free slot of the team on its side; if that slot
    was used before, the link is a guess and the track is flagged `reid_uncertain`.
    """
    links = SlotLinks()
    slots = {n: _Slot(n) for n in SLOTS}
    max_gap = reid_max_gap_s * fps
    group = max(1, round(group_s * fps))
    spans = _spans(tracked)
    i = 0
    while i < len(spans):
        j = i + 1
        while j < len(spans) and spans[j].start - spans[i].start <= group:
            j += 1
        batch, i = spans[i:j], j
        start = batch[0].start
        sides = _team_sides(slots, start - 1, size_m)
        free = [s for s in slots.values() if s.busy_until < start]
        cost = np.full((len(batch), len(free)), np.inf)
        for r, tr in enumerate(batch):
            tr_side = str(side_of(tr.start_xy[1], size_m))
            for c, sl in enumerate(free):
                if sl.last_xy is None or sides[sl.team] != tr_side:
                    continue
                if tr.start - sl.busy_until > max_gap:
                    continue
                d = math.dist(sl.last_xy, tr.start_xy)
                if d <= reid_max_dist_m:
                    cost[r, c] = d
        plan: dict[int, tuple[_Slot, str, bool]] = {}
        for r, c in _best_assignment(cost) if free else []:
            plan[r] = (free[c], "reid", False)
        claimed = {sl.name for sl, _, _ in plan.values()}
        for r, tr in enumerate(batch):
            if r in plan:
                continue
            tr_side = str(side_of(tr.start_xy[1], size_m))
            pool = [s for s in free if s.name not in claimed]
            same = [s for s in pool if sides[s.team] == tr_side]
            pick = sorted(same or pool, key=lambda s: (bool(s.spans), s.busy_until, s.name))
            if not pick:
                links.unassigned.append(tr.track_id)
                continue
            sl = pick[0]
            claimed.add(sl.name)
            plan[r] = (sl, "guess" if sl.spans else "new", bool(sl.spans) or not same)
        for r in sorted(plan):
            sl, how, uncertain = plan[r]
            tr = batch[r]
            sl.spans.append(tr)
            links.track_slot[tr.track_id] = sl.name
            links.track_uncertain[tr.track_id] = uncertain
            links.events.append(
                {"track_id": tr.track_id, "slot": sl.name, "frame": tr.start, "how": how}
            )
    return links


# ----------------------------------------------------------------------------- 5. densify
def densify(df: pd.DataFrame, max_gap_frames: int) -> pd.DataFrame:
    """Linearly interpolate rows between detections of the same track (gap <= max)."""
    if df.empty:
        return df.assign(interpolated=pd.Series(dtype=bool))
    num = ["x1", "y1", "x2", "y2", "conf"]
    out: list[pd.DataFrame] = []
    for _, rows in df.sort_values("frame").groupby("track_id", sort=False):
        rows = rows.assign(interpolated=False)
        out.append(rows)
        frames = rows["frame"].to_numpy(np.int64)
        vals = rows[num].to_numpy(np.float64)
        for k in range(len(frames) - 1):
            gap = int(frames[k + 1] - frames[k])
            if gap <= 1 or gap > max_gap_frames:
                continue
            t = np.arange(1, gap, dtype=np.float64)[:, None] / gap
            interp = vals[k] + t * (vals[k + 1] - vals[k])
            fill = pd.DataFrame(interp, columns=num)
            fill["frame"] = frames[k] + np.arange(1, gap)
            for col in rows.columns:
                if col not in fill.columns and col not in ("foot_x", "foot_y", "cx", "cy"):
                    fill[col] = rows[col].iloc[k]
            fill["interpolated"] = True
            out.append(fill)
    res = pd.concat(out, ignore_index=True).sort_values(["frame", "player_id"], kind="stable")
    return res.reset_index(drop=True)


# ----------------------------------------------------------------------------- 6. smoothing
class OneEuro:
    """One-Euro filter (Casiez et al., CHI 2012) for 2-D points with variable dt."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x: FloatArray | None = None
        self.dx = np.zeros(2)

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: FloatArray, dt: float) -> FloatArray:
        if self.x is None:
            self.x = x.copy()
            return self.x
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * (x - self.x) / dt + (1.0 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1.0 - a) * self.x
        return self.x


@dataclass(frozen=True)
class SmoothParams:
    fps: float
    max_speed_mps: float
    max_gap_frames: int  # a longer gap restarts the filter
    min_cutoff: float
    beta: float
    d_cutoff: float


def smooth(df: pd.DataFrame, p: SmoothParams) -> tuple[pd.DataFrame, int]:
    """Smooth foot positions per player, compute speed (m/s), drop tracking jumps.

    A position implying more than `max_speed_mps` from the last accepted one is a tracking
    jump and is rejected (spec). If rejections persist past `max_gap_frames` the player
    really is elsewhere (e.g. a wrong merge) and the filter restarts there.
    Returns (rows with `sx`, `sy`, `speed`, rows rejected).
    """
    if df.empty:
        return df.assign(sx=[], sy=[], speed=[]), 0
    keep = np.ones(len(df), dtype=bool)
    sx = np.full(len(df), np.nan)
    sy = np.full(len(df), np.nan)
    speed = np.full(len(df), np.nan)
    df = df.sort_values(["player_id", "frame"], kind="stable").reset_index(drop=True)
    rejected = 0
    for _, rows in df.groupby("player_id", sort=False):
        flt: OneEuro | None = None
        last_f: int | None = None
        last_raw: FloatArray | None = None
        last_s: FloatArray | None = None
        for i, f, x, y in zip(rows.index, rows["frame"], rows["cx"], rows["cy"], strict=True):
            pt = np.array([x, y], dtype=np.float64)
            if not np.isfinite(pt).all():
                keep[i] = False
                continue
            if last_f is not None and last_raw is not None:
                dt = (int(f) - last_f) / p.fps
                gap = int(f) - last_f
                if gap > p.max_gap_frames:
                    flt = None
                elif float(np.linalg.norm(pt - last_raw)) / dt > p.max_speed_mps:
                    keep[i] = False
                    rejected += 1
                    continue
            if flt is None:
                flt = OneEuro(p.min_cutoff, p.beta, p.d_cutoff)
                cur = flt(pt, 1.0 / p.fps)
                v = 0.0
            else:
                assert last_f is not None and last_s is not None
                dt = (int(f) - last_f) / p.fps
                cur = flt(pt, dt).copy()
                v = float(np.linalg.norm(cur - last_s)) / dt
            sx[i], sy[i], speed[i] = cur[0], cur[1], v
            last_f, last_raw, last_s = int(f), pt, cur.copy()
    out = df.assign(sx=sx, sy=sy, speed=speed)[keep]
    out = out.sort_values(["frame", "player_id"], kind="stable").reset_index(drop=True)
    return out, rejected
