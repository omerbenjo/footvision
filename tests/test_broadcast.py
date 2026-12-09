from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from footvision.broadcast.points import (
    build_points,
    rally_window,
    score_chain,
    segments,
    write_template,
)
from footvision.broadcast.run import analyse
from footvision.broadcast.scoreboard import (
    ScoreboardReader,
    ScoreFrame,
    ScoreState,
    parse_number,
    stable_states,
)
from footvision.broadcast.transitions import (
    Wipe,
    thumb_mask,
    wipe_colours,
    wipe_episodes,
    wipe_fraction,
)
from footvision.config import BroadcastConfig, BroadcastFile, ScoreboardLayout

Image = NDArray[np.uint8]
CFG = BroadcastConfig()
W, H = 320, 180
LAYOUT = ScoreboardLayout(logo=(0, 0, 40, 40), points=((50, 0, 70, 20), (50, 20, 70, 40)))
BLUE, CREAM = (140, 90, 0), (210, 240, 250)


def grey_of(d: int) -> int:
    return 30 + 20 * d


def fake_reader(img: Image) -> tuple[str, float]:
    """Reads the digit encoded as the crop's grey level (see `frame`)."""
    core = img[10:-10, 10:-10]
    return str(round((float(core.mean()) - 30) / 20)), 0.9


def frame(a: int | None, b: int | None, seed: int = 0, logo: bool = True) -> Image:
    rng = np.random.default_rng(seed)
    f = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    if logo:
        f[0:40, 0:40] = 0
        f[5:35, 5:20] = 255  # fixed scoreboard pattern
    if a is not None and b is not None:
        f[0:20, 50:70] = grey_of(a)
        f[20:40, 50:70] = grey_of(b)
    return f


def wipe_frame(radius: int) -> Image:
    f = np.zeros((H, W, 3), np.uint8)
    f[:] = CREAM
    yy, xx = np.mgrid[:H, :W]
    f[(yy - H // 2) ** 2 + (xx - W // 2) ** 2 < radius**2] = BLUE
    return f


def state(start: float, end: float, a: int, b: int) -> ScoreState:
    return ScoreState(start, end, (a, b), (None, None))


def test_parse_number() -> None:
    assert parse_number("。", 0.9, 0.5) == 0
    assert parse_number("12", 0.9, 0.5) == 12
    assert parse_number("12", 0.4, 0.5) is None
    assert parse_number("1a", 0.9, 0.5) is None
    assert parse_number("123", 0.9, 0.5) is None


def test_reader_reads_and_caches() -> None:
    reader = ScoreboardReader(LAYOUT, frame(0, 0), fake_reader, CFG)
    assert reader.read(0.0, frame(3, 5)) == ScoreFrame(0.0, True, (3, 5), crops=(0, 1, -1, -1))
    calls = reader.ocr_calls
    assert reader.read(0.2, frame(3, 5, seed=1)).points == (3, 5)
    assert reader.ocr_calls == calls  # digits unchanged: no new OCR
    assert reader.read(0.4, frame(4, 5)).points == (4, 5)
    assert not reader.read(0.6, frame(4, 5, logo=False)).visible


def test_stable_states() -> None:
    frames = [ScoreFrame(t / 5, True, (1, 0)) for t in range(10)]
    frames += [ScoreFrame(2.0, True, (9, 9))]  # one-frame glitch
    frames += [ScoreFrame(2.2 + t / 5, True, (1, 0)) for t in range(5)]
    frames += [ScoreFrame(3.2, False)] + [ScoreFrame(4 + t / 5, True, (1, 1)) for t in range(10)]
    states = stable_states(frames, CFG)
    assert [s.points for s in states] == [(1, 0), (1, 1)]
    assert states[0].start == 0.0 and states[0].end == pytest.approx(3.0)


def test_score_chain_drops_operator_typos() -> None:
    states = [state(0, 30, 4, 8), state(31, 33, 4, 9), state(34, 36, 3, 9), state(37, 60, 5, 8),
              state(61, 90, 5, 9), state(91, 120, 5, 10)]  # fmt: skip
    kept = [states[i].points for i in score_chain(states, CFG)]
    assert kept == [(4, 8), (5, 8), (5, 9), (5, 10)]


def test_build_points_sets_jumps_and_rallies() -> None:
    states = [state(0, 30, 12, 16), state(40, 60, 12, 17), state(100, 120, 0, 0),
              state(130, 150, 1, 0), state(160, 180, 3, 0)]  # fmt: skip
    wipes = [Wipe(32, 33), Wipe(41, 42), Wipe(70, 71), Wipe(125, 126), Wipe(135, 136)]
    points, ignored = build_points(states, wipes, CFG)
    assert not ignored
    assert [(p.set_no, p.number, p.after, p.winner) for p in points] == [
        (1, 1, (12, 17), 1),
        (1, 2, (12, 18), 1),  # the set's last point, never on the board
        (2, 1, (1, 0), 0),
        (2, 3, (3, 0), None),  # 1-0 -> 3-0: a point is missing
    ]
    assert points[1].note.startswith("set point inferred")
    assert points[3].note.startswith("score jumped")
    # score changed at 40, inside the replay 33-41: the rally ends where the replay starts
    assert (points[0].rally_start_s, points[0].rally_end_s) == (None, 33)
    # 1-0 at 130, during the replay 126-135: rally from the previous change (100) to 126
    assert (points[2].rally_start_s, points[2].rally_end_s) == (100, 126)
    # 3-0 at 160: live footage resumed after the replay 126-135 (its closing wipe)
    assert (points[3].rally_start_s, points[3].rally_end_s) == (135, 160)


def test_segments_alternate() -> None:
    segs = segments([Wipe(0, 1), Wipe(30, 31), Wipe(40, 41), Wipe(45, 46), Wipe(80, 81)], CFG)
    assert [s.replay for s in segs] == [False, True, False, False]
    # live footage resumes after the replay 31-40 and its closing wipe (40-41)
    assert rally_window(500, None, segs) == (41, 500)
    assert rally_window(35, 10, segs) == (10, 31)  # change during the replay
    # the board changed 1 s after the replay ended: the rally is the live footage before it
    assert rally_window(42, 5, segs, min_live=3) == (5, 30)
    assert rally_window(42, 5, segs) == (41, 42)


def test_wipes() -> None:
    keep = thumb_mask((H, W), [(0, 0, 960, 108)], (1920, 1080))
    assert not keep[0:18, 0:160].any() and keep[18:, :].all()
    colours = wipe_colours([wipe_frame(40), wipe_frame(70)], keep, CFG)
    seq = [frame(1, 1), wipe_frame(30), wipe_frame(60), frame(1, 1, 2), wipe_frame(50)]
    fracs = [wipe_fraction(f, colours, keep, CFG) for f in seq]
    assert fracs[0] < CFG.wipe_min_frac and min(fracs[1], fracs[2], fracs[4]) > 0.9
    eps = wipe_episodes([0.0, 0.2, 0.4, 0.6, 0.8], fracs, CFG)
    assert eps == [Wipe(0.2, 0.8)]  # the one normal frame between wipes is bridged


def test_analyse_and_template(tmp_path: Path) -> None:
    seq: list[Image] = []
    for a, b in [(0, 0), (1, 0), (1, 1)]:
        seq += [frame(a, b, seed=i) for i in range(20)] + [wipe_frame(60)] * 3
    frames = [(i / CFG.sample_fps, f) for i, f in enumerate(seq)]
    layout = BroadcastFile(
        name="t", frame_size=(W, H), reference_s=0, scoreboard=LAYOUT, wipe_examples_s=[1]
    )
    report = analyse(frames, layout, frame(0, 0), [wipe_frame(60)], fake_reader, CFG)
    assert [p["after"] for p in report["points"]] == [(1, 0), (1, 1)]
    assert len(report["wipes"]) == 3
    assert not any("jumped" in p["note"] or "corrected" in p["note"] for p in report["points"])
    from footvision.broadcast.points import Point

    pts = [Point.from_report(p) for p in report["points"]]
    assert all("note_he" in p for p in report["points"])
    out = write_template(pts, ("A", "B"), tmp_path / "t.csv")
    rows = list(csv.reader(out.open(encoding="utf-8-sig")))
    assert len(rows) == 3 and rows[1][4] == "A" and rows[2][4] == "B"
