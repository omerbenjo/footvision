"""From scoreboard states and replay wipes to a list of points with their rally windows.

Operators mistype scores and correct them a few seconds later, so the score sequence on
screen is not monotonic. `score_chain` picks the longest-lasting sequence of states in which
the score only goes up (or resets for a new set): a mistyped score is on screen for a moment,
the corrected one until the next point. States left out are reported for review, and so are
jumps of more than one point (a point the video skipped or the reader missed).

Footage between two wipes is a replay when it is short (`replay_max_s`) and follows live
footage; everything else is live. A point's rally is the live footage between the previous
score change and this one; when the score changes during a replay, the rally ends where the
replay starts. Replays are never part of a rally, so each rally is counted once.
"""

from __future__ import annotations

import csv
import itertools
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from footvision.broadcast.scoreboard import ScoreState
from footvision.broadcast.transitions import Wipe
from footvision.config import BroadcastConfig


def _total(s: ScoreState) -> int:
    return s.points[0] + s.points[1]


def _step(a: ScoreState, b: ScoreState, cfg: BroadcastConfig) -> tuple[bool, int]:
    """(allowed, points skipped) for state `a` followed by state `b`."""
    if _total(a) >= cfg.set_reset_min_total and _total(b) <= 1:
        return True, 0  # new set (0-0 or its first point)
    da, db = b.points[0] - a.points[0], b.points[1] - a.points[1]
    if da < 0 or db < 0 or da + db == 0:
        return False, 0
    return True, da + db - 1


def score_chain(states: list[ScoreState], cfg: BroadcastConfig) -> list[int]:
    """Indices of the states kept: maximal on-screen time, minus a penalty per skipped point."""
    if not states:
        return []
    n = len(states)
    best = [s.duration for s in states]
    prev = [-1] * n
    for j in range(n):
        for i in range(j):
            ok, skipped = _step(states[i], states[j], cfg)
            if not ok:
                continue
            value = best[i] + states[j].duration - skipped * cfg.missed_point_penalty_s
            if value > best[j]:
                best[j], prev[j] = value, i
    j = max(range(n), key=lambda k: (best[k], k))  # ties: the chain reaching further
    chain = []
    while j >= 0:
        chain.append(j)
        j = prev[j]
    return chain[::-1]


@dataclass(frozen=True)
class Point:
    set_no: int
    number: int  # within the set
    before: tuple[int, int]
    after: tuple[int, int]
    winner: int | None  # 0 = team on the scoreboard's top row, 1 = bottom row
    score_change_s: float
    rally_start_s: float | None
    rally_end_s: float | None
    note: str = ""

    @classmethod
    def from_report(cls, d: dict[str, Any]) -> Point:
        """A Point back from its points.json entry (extra keys such as note_he are skipped)."""
        keys = {f.name for f in fields(cls)}
        kept = {k: v for k, v in d.items() if k in keys}
        return cls(**{**kept, "before": tuple(d["before"]), "after": tuple(d["after"])})


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    replay: bool


def segments(wipes: list[Wipe], cfg: BroadcastConfig) -> list[Segment]:
    """Footage between consecutive wipes, marked replay or live (replays never follow replays)."""
    out: list[Segment] = []
    for a, b in itertools.pairwise(wipes):
        short = b.start - a.end <= cfg.replay_max_s
        out.append(Segment(a.end, b.start, short and not (out and out[-1].replay)))
    return out


def rally_window(
    change: float, prev_change: float | None, segs: list[Segment], min_live: float = 0.0
) -> tuple[float | None, float]:
    """The latest stretch of live footage of at least `min_live` s after `prev_change` and
    before the score changed (or before the replay the change falls in). Operators sometimes
    update the board only after the replay; the moment of live footage between the replay and
    the change is then not the rally. Start is None when nothing bounds the window."""
    end = change
    for seg in segs:
        if seg.replay and seg.start - 1.0 <= change <= seg.end:
            end = seg.start  # the score was updated during the replay
            break
    pieces: list[tuple[float | None, float]] = []
    cursor = prev_change
    for k, seg in enumerate(segs):  # live = between replays (and their wipes), in the window
        if not seg.replay or seg.end <= (cursor if cursor is not None else -1e18):
            continue
        if seg.start >= end:
            break
        before = segs[k - 1].end if k > 0 else seg.start  # where the opening wipe began
        if cursor is None or before > cursor:
            pieces.append((cursor, min(before, end)))
        cursor = segs[k + 1].start if k + 1 < len(segs) else seg.end  # after the closing wipe
    if cursor is None or cursor < end:
        pieces.append((cursor, end))
    for start, stop in reversed(pieces):
        if start is None or stop - start >= min_live:
            return start, stop
    return pieces[-1]


def build_points(
    states: list[ScoreState], wipes: list[Wipe], cfg: BroadcastConfig
) -> tuple[list[Point], list[ScoreState]]:
    """Points along the score chain, and the states left out of it (scoreboard glitches).

    A set's last point is often never shown (the board jumps to the next set); it is added
    with the set's leader as winner and a note, for review.
    """
    keep = score_chain(states, cfg)
    chain = [states[i] for i in keep]
    ignored = [s for i, s in enumerate(states) if i not in set(keep)]
    segs = segments(wipes, cfg)
    points: list[Point] = []
    set_no, number = 1, 0
    prev_change: float | None = None

    def add(before: tuple[int, int], after: tuple[int, int], change: float, note: str) -> None:
        nonlocal number, prev_change
        da, db = after[0] - before[0], after[1] - before[1]
        winner = 0 if (da, db) == (1, 0) else 1 if (da, db) == (0, 1) else None
        number += max(da + db, 1)
        if winner is None and not note:
            note = f"score jumped {before[0]}-{before[1]} -> {after[0]}-{after[1]}"
        if any(prev_change is not None and prev_change < s.start < change for s in ignored):
            note = (note + "; " if note else "") + "scoreboard corrected here: check"
        start, end = rally_window(change, prev_change, segs, cfg.rally_check_min_s)
        length = None if start is None else end - start
        if length is None or not cfg.rally_check_min_s <= length <= cfg.rally_check_max_s:
            note = (note + "; " if note else "") + "rally window unclear: check"
        points.append(Point(set_no, number, before, after, winner, change, start, end, note))
        prev_change = change

    for a, b in itertools.pairwise(chain):
        if _total(a) >= cfg.set_reset_min_total and _total(b) <= 1:
            pa, pb = a.points
            if pa != pb:  # the set's final point, not shown on the board
                final = (pa + 1, pb) if pa > pb else (pa, pb + 1)
                add(a.points, final, a.end, "set point inferred: not shown on the scoreboard")
            set_no, number = set_no + 1, 0
            if _total(b) == 1:
                add((0, 0), b.points, b.start, "")
            else:
                prev_change = b.start
            continue
        add(a.points, b.points, b.start, "")
    return points, ignored


def _clock(s: float | None) -> str:
    return "" if s is None else f"{int(s // 60)}:{int(s % 60):02d}"


TEMPLATE_COLUMNS = [
    "מערכה", "נקודה", "תוצאה לפני", "תוצאה אחרי", "מי זכה לפי הלוח", "ראלי מ-", "ראלי עד",
    "הלוח התעדכן ב-", "הערת מערכת", "תוקף (שם)",
    "סוג: 1-6 / אאוט / רשת / free ball / shark", "היריב הציל? (כן/לא)",
    "נגיעה ברשת של שחקן (שם)", "הערות",
]  # fmt: skip


NOTES_HE = {
    "score jumped": "הלוח קפץ",
    "scoreboard corrected here: check": "הלוח תוקן כאן: לבדוק",
    "rally window unclear: check": "חלון הראלי לא ברור: לבדוק",
    "set point inferred: not shown on the scoreboard": "נקודת סיום מערכה משוערת: לא הוצגה בלוח",
    "no main-camera footage: check": "אין צילום מהמצלמה הראשית: לבדוק",
}


def note_he(note: str) -> str:
    for en, he in NOTES_HE.items():
        note = note.replace(en, he)
    return note


def write_template(points: list[Point], teams: tuple[str, str], path: Path) -> Path:
    """A CSV (Excel-friendly UTF-8) for annotating attacks, one row per point to start with."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(TEMPLATE_COLUMNS)
        for p in points:
            winner = "" if p.winner is None else teams[p.winner]
            before, after = "-".join(map(str, p.before)), "-".join(map(str, p.after))
            w.writerow([p.set_no, p.number, before, after, winner, _clock(p.rally_start_s),
                        _clock(p.rally_end_s), _clock(p.score_change_s), note_he(p.note),
                        "", "", "", "", ""])  # fmt: skip
    return path


def points_report(
    points: list[Point], ignored: list[ScoreState], wipes: list[Wipe]
) -> dict[str, Any]:
    return {
        "points": [{**asdict(p), "note_he": note_he(p.note)} for p in points],
        "ignored_states": [asdict(s) for s in ignored],
        "wipes": [asdict(w) for w in wipes],
        "flagged": sum(1 for p in points if p.note),
    }
