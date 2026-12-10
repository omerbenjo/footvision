"""Scoreboard reading: per sampled frame, is the scoreboard on screen and what does it show.

Digits are read with an OCR model (`DigitReader`); a crop is re-read only when its pixels
change, so a 45-minute match needs a few thousand OCR calls. Each read crop is also kept as
digit shapes (`CropRead`), so `run.relabel` can re-read every frame with digit templates.
Single frames are noisy (compression, overlapping graphics, operator typos), so
`stable_states` keeps only scores that stay on screen for `broadcast.min_state_s`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from footvision.broadcast.digits import CropRead, segment
from footvision.config import Box, BroadcastConfig, ScoreboardLayout

Image = NDArray[np.uint8]
Pair = tuple[int, int]

# Characters OCR returns for digits on these scoreboards.
LOOKALIKES = {"。": "0", "O": "0", "o": "0", "D": "0", "I": "1", "l": "1", "|": "1", "S": "5",
              "B": "8"}  # fmt: skip


class DigitReader(Protocol):
    def __call__(self, image: Image) -> tuple[str, float]:
        """Text and confidence for a crop holding one number."""
        ...


class RapidDigitReader:  # pragma: no cover - needs the `broadcast` extra
    """PaddleOCR recognition model (Apache-2.0) through rapidocr-onnxruntime (Apache-2.0)."""

    def __init__(self) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise RuntimeError("OCR is not installed; run `uv sync --extra broadcast`") from exc
        self.ocr: Any = RapidOCR()

    def __call__(self, image: Image) -> tuple[str, float]:
        res, _ = self.ocr(image, use_det=False, use_cls=False)
        return (str(res[0][0]), float(res[0][1])) if res else ("", 0.0)


def crop(frame: Image, box: Box) -> Image:
    x1, y1, x2, y2 = box
    return frame[y1:y2, x1:x2]


def zscore(image: Image) -> NDArray[np.float64]:
    g = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2GRAY).astype(np.float64).ravel()
    return np.asarray((g - g.mean()) / (g.std() + 1e-6), dtype=np.float64)


def parse_number(text: str, conf: float, min_conf: float) -> int | None:
    if conf < min_conf:
        return None
    s = "".join(LOOKALIKES.get(ch, ch) for ch in text.strip())
    return int(s) if s.isdigit() and len(s) <= 2 else None


def prepare(image: Image, scale: float, invert: bool) -> Image:
    big = cv2.resize(np.ascontiguousarray(image), None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_CUBIC)  # fmt: skip
    if invert:
        big = 255 - big
    return np.asarray(cv2.copyMakeBorder(big, 10, 10, 10, 10, cv2.BORDER_REPLICATE), np.uint8)


@dataclass(frozen=True)
class ScoreFrame:
    t: float
    visible: bool
    points: tuple[int | None, int | None] = (None, None)
    sets: tuple[int | None, int | None] = (None, None)
    crops: tuple[int, int, int, int] = (-1, -1, -1, -1)  # CropRead ids: points a, b; sets a, b


class ScoreboardReader:
    """Reads one broadcast's scoreboard; keeps the last crop per box to skip unchanged ones."""

    def __init__(
        self, layout: ScoreboardLayout, reference: Image, reader: DigitReader, cfg: BroadcastConfig
    ) -> None:
        self.layout, self.reader, self.cfg = layout, reader, cfg
        self.logo = zscore(crop(reference, layout.logo))
        self._last: dict[str, tuple[NDArray[np.float32], int | None, int]] = {}
        self.crops: list[CropRead] = []
        self.ocr_calls = 0

    def visible(self, frame: Image) -> bool:
        corr = float(zscore(crop(frame, self.layout.logo)) @ self.logo) / self.logo.size
        return corr >= self.cfg.logo_min_corr

    def _number(self, key: str, image: Image, invert: bool) -> tuple[int | None, int]:
        """The OCR's value and the id of the CropRead behind it."""
        grey = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2GRAY).astype(np.float32)
        last = self._last.get(key)
        if (
            last is not None
            and last[0].shape == grey.shape
            and float(np.abs(grey - last[0]).mean()) <= self.cfg.crop_change
        ):
            return last[1], last[2]
        text, conf = self.reader(prepare(image, self.cfg.ocr_scale, invert))
        self.ocr_calls += 1
        value = parse_number(text, conf, self.cfg.ocr_min_conf)
        self.crops.append(CropRead(segment(image, invert, self.cfg), text, conf))
        self._last[key] = (grey, value, len(self.crops) - 1)
        return value, len(self.crops) - 1

    def read(self, t: float, frame: Image) -> ScoreFrame:
        if not self.visible(frame):
            return ScoreFrame(t, False)
        lay = self.layout
        (pa, ia), (pb, ib) = (
            self._number(f"p{i}", crop(frame, b), False) for i, b in enumerate(lay.points)
        )
        sets: tuple[int | None, int | None] = (None, None)
        ids = [-1, -1]
        if lay.sets is not None:
            inv = lay.sets_light_on_dark
            (sa, ja), (sb, jb) = (
                self._number(f"s{i}", crop(frame, b), inv) for i, b in enumerate(lay.sets)
            )
            sets, ids = (sa, sb), [ja, jb]
        return ScoreFrame(t, True, (pa, pb), sets, (ia, ib, ids[0], ids[1]))


@dataclass(frozen=True)
class ScoreState:
    """A score that stayed on screen from `start` to `end` (s)."""

    start: float
    end: float
    points: Pair
    sets: tuple[int | None, int | None]

    @property
    def duration(self) -> float:
        return self.end - self.start


def stable_states(frames: Iterable[ScoreFrame], cfg: BroadcastConfig) -> list[ScoreState]:
    """Runs of one readable score, gaps up to `state_gap_s`, at least `min_state_s` long."""
    runs: list[tuple[float, float, Pair, list[tuple[int | None, int | None]]]] = []
    for f in frames:
        a, b = f.points
        if not f.visible or a is None or b is None:
            continue
        if runs and runs[-1][2] == (a, b) and f.t - runs[-1][1] <= cfg.state_gap_s:
            start, _, pts, sets = runs[-1]
            runs[-1] = (start, f.t, pts, [*sets, f.sets])
        else:
            runs.append((f.t, f.t, (a, b), [f.sets]))
    # A run's last sample stands for one sampling interval, so a score seen in n samples was
    # on screen for about n / sample_fps seconds.
    step = 1.0 / cfg.sample_fps

    def lasted(run: tuple[float, float, Pair, list[tuple[int | None, int | None]]]) -> float:
        return run[1] - run[0] + step

    # A short run between two runs of the same score is a glitch: drop it, join the two.
    i = 1
    while i < len(runs) - 1:
        prev_run, run, next_run = runs[i - 1], runs[i], runs[i + 1]
        short = lasted(run) < cfg.min_state_s
        if short and prev_run[2] == next_run[2] and next_run[0] - prev_run[1] <= cfg.state_gap_s:
            runs[i - 1 : i + 2] = [
                (prev_run[0], next_run[1], prev_run[2], prev_run[3] + next_run[3])
            ]
            i = max(i - 1, 1)
        else:
            i += 1
    out: list[ScoreState] = []
    for run in runs:
        start, end, pts, sets = run
        if lasted(run) < cfg.min_state_s:
            continue
        known = Counter(s for s in sets if None not in s).most_common(1)
        sets_seen = known[0][0] if known else (None, None)
        if out and out[-1].points == pts:  # same score, the board was only hidden meanwhile
            out[-1] = ScoreState(out[-1].start, end, pts, out[-1].sets)
        else:
            out.append(ScoreState(start, end, pts, sets_seen))
    return out
