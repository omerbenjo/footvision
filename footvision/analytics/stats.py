"""Stats engine (Phase 4): layer 2 of the output, computed only from `match_events.json`
plus player positions (spec "Events, stats and insights").

Per player: running distance (total and in play), heatmap, body-part distribution, touch
types, landing points of serves and attacks, points won on serve and on reception, shark
attacks. Per pair: the same aggregated, plus mean touches per rally on its own side.

Rallies whose landing is within `stats.line_uncertain_m` of a line are excluded from every
success percentage (spec), and counted in `excluded_uncertain`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from footvision.schemas import MatchEvents, Rally, TouchType

SLOTS = ("A1", "A2", "B1", "B2")
HEATMAP_MARGIN_M = 2.0


@dataclass(frozen=True)
class StatsParams:
    size_m: float
    fps: float
    cell_m: float
    max_step_frames: int  # positions further apart than this are not joined into distance


def _pct(won: int, n: int) -> float | None:
    return None if n == 0 else round(100.0 * won / n, 1)


def in_play_mask(frames: np.ndarray, rallies: Iterable[Rally]) -> np.ndarray:
    mask = np.zeros(len(frames), dtype=bool)
    for r in rallies:
        mask |= (frames >= r.start_frame) & (frames <= r.end_frame)
    return mask


def distance(rows: pd.DataFrame, max_step: int) -> float:
    """Path length (m) over consecutive positions of one player."""
    if len(rows) < 2:
        return 0.0
    rows = rows.sort_values("frame")
    f = rows["frame"].to_numpy(np.int64)
    xy = rows[["cx", "cy"]].to_numpy(np.float64)
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    ok = (np.diff(f) <= max_step) & np.isfinite(step)
    return float(step[ok].sum())


def heatmap(rows: pd.DataFrame, p: StatsParams) -> dict[str, Any]:
    """Seconds spent per cell over the court plus a 2 m margin (x across, y along)."""
    m = HEATMAP_MARGIN_M
    x_edges = np.arange(-m, p.size_m + m + 1e-9, p.cell_m)
    y_edges = np.arange(-m, 2 * p.size_m + m + 1e-9, p.cell_m)
    h, _, _ = np.histogram2d(rows["cx"], rows["cy"], bins=[x_edges, y_edges])
    return {
        "cell_m": p.cell_m,
        "origin": [-m, -m],
        "shape": [len(x_edges) - 1, len(y_edges) - 1],
        "seconds": np.round(h / p.fps, 2).tolist(),
    }


def _team_won(r: Rally, team: str) -> bool | None:
    if r.winner_team is None or r.uncertain:
        return None
    return r.winner_team == team


def player_stats(
    slot: str, events: MatchEvents, players: pd.DataFrame, p: StatsParams
) -> dict[str, Any]:
    team = slot[0]
    rows = players[players["player_id"] == slot]
    in_play = rows[in_play_mask(rows["frame"].to_numpy(np.int64), events.rallies)]
    touches = [(r, t) for r in events.rallies for t in r.touches if t.player == slot]
    serves = [(r, t) for r, t in touches if t.type == TouchType.SERVE]
    receptions = [(r, t) for r, t in touches if t.type == TouchType.RECEPTION]
    attacks = [(r, t) for r, t in touches if t.type == TouchType.ATTACK]

    def outcome(items: list[Any]) -> dict[str, Any]:
        decided = [w for r, _ in items if (w := _team_won(r, team)) is not None]
        won = sum(decided)
        return {
            "n": len(items),
            "decided": len(decided),
            "won": won,
            "win_pct": _pct(won, len(decided)),
        }

    return {
        "slot": slot,
        "team": team,
        "distance_m": round(distance(rows, p.max_step_frames), 1),
        "distance_in_play_m": round(distance(in_play, p.max_step_frames), 1),
        "touches": len(touches),
        "touches_by_body_part": dict(Counter(t.body_part.value for _, t in touches)),
        "touches_by_type": dict(Counter(t.type.value for _, t in touches)),
        "shark_attacks": sum(t.shark for _, t in attacks),
        "serves": {
            **outcome(serves),
            "landing": [list(t.ball_landing_xy) for _, t in serves if t.ball_landing_xy],
        },
        "receptions": outcome(receptions),
        "attacks": {
            **outcome(attacks),
            "landing": [list(t.ball_landing_xy) for _, t in attacks if t.ball_landing_xy],
        },
        "heatmap": heatmap(in_play, p),
    }


def team_stats(team: str, events: MatchEvents) -> dict[str, Any]:
    decided = [r for r in events.rallies if r.winner_team is not None and not r.uncertain]
    served = [r for r in decided if r.serving_team == team]
    received = [r for r in decided if r.serving_team not in (None, team)]
    own_touches = [sum(t.player[0] == team for t in r.touches) for r in events.rallies]
    return {
        "players": [s for s in SLOTS if s[0] == team],
        # the score counts every point; only percentages leave uncertain rallies out
        "points_won": sum(r.winner_team == team for r in events.rallies),
        "on_serve": {
            "n": len(served),
            "won": sum(r.winner_team == team for r in served),
            "win_pct": _pct(sum(r.winner_team == team for r in served), len(served)),
        },
        "on_reception": {
            "n": len(received),
            "won": sum(r.winner_team == team for r in received),
            "win_pct": _pct(sum(r.winner_team == team for r in received), len(received)),
        },
        "mean_touches_per_rally": (round(float(np.mean(own_touches)), 2) if own_touches else None),
        "faults": sum(
            1 for r in events.rallies if r.fault and r.touches and r.touches[-1].player[0] == team
        ),
    }


def compute_stats(
    events: MatchEvents, players: pd.DataFrame, p: StatsParams, names: dict[str, str]
) -> dict[str, Any]:
    """`players`: frame, player_id, cx, cy (One-Euro smoothed feet, final slots)."""
    return {
        "video_id": events.video_id,
        "pipeline_version": events.pipeline_version,
        "fps": p.fps,
        "court_size_m": p.size_m,
        "low_reliability": events.low_reliability,
        "rallies": len(events.rallies),
        "decided_rallies": sum(
            r.winner_team is not None and not r.uncertain for r in events.rallies
        ),
        "excluded_uncertain": sum(r.uncertain for r in events.rallies),
        "end_reasons": dict(Counter(r.end_reason or "unknown" for r in events.rallies)),
        "names": names,
        "players": {s: player_stats(s, events, players, p) for s in SLOTS},
        "teams": {t: team_stats(t, events) for t in ("A", "B")},
    }
