"""Main-camera shots: which seconds of a broadcast show live play from the wide side camera.

Rallies are filmed live from one wide side camera. Between rallies the broadcast cuts to
close-ups, other cameras and replays, and operators sometimes update the board only after the
replay, so the time between two score changes holds more than the rally (ADR-0036).

A linear classifier on ImageNet ResNet-18 features of one frame per second tells the main
camera from everything else. It is fitted per broadcast source from a few hundred labelled
seconds (`load_labels`). Live footage is main camera outside replays (`points.segments`), and
each point gets the live stretches between its previous score change and its own.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from footvision.broadcast.points import Point, Segment
from footvision.broadcast.transitions import Wipe
from footvision.config import BroadcastConfig

FloatArray = NDArray[np.float64]


def load_labels(path: Path) -> dict[int, bool]:
    """Labelled seconds from lines `<start>[-<end>] M|O [step]` (M = main camera; `#` starts a
    comment). A range covers start..end every `step` s (default 4, the labelling sheets)."""
    out: dict[int, bool] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#")[0].split()
        if not line:
            continue
        if len(line) not in (2, 3) or line[1] not in ("M", "O"):
            raise ValueError(f"{path}: bad label line {raw!r}")
        first, _, last = line[0].partition("-")
        step = int(line[2]) if len(line) == 3 else 4
        for t in range(int(first), int(last or first) + 1, step):
            out[t] = line[1] == "M"
    return out


@dataclass(frozen=True)
class ShotClassifier:
    mean: FloatArray
    std: FloatArray
    weights: FloatArray
    bias: float

    @classmethod
    def fit(
        cls, features: FloatArray, labels: Sequence[bool], l2: float, iters: int
    ) -> ShotClassifier:
        """L2-regularised logistic regression on standardised features (L-BFGS)."""
        import torch

        x = np.asarray(features, dtype=np.float64)
        mean, std = x.mean(0), x.std(0) + 1e-6
        xt = torch.tensor((x - mean) / std)
        yt = torch.tensor(np.asarray(labels, dtype=np.float64))
        w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=iters)

        def step() -> torch.Tensor:
            opt.zero_grad()
            logits = xt @ w + b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt)
            loss = loss + l2 * (w**2).sum()
            loss.backward()  # type: ignore[no-untyped-call]
            return loss

        opt.step(step)  # type: ignore[no-untyped-call]
        return cls(mean, std, w.detach().numpy().copy(), float(b.item()))

    def prob(self, features: FloatArray) -> FloatArray:
        z = ((np.asarray(features, dtype=np.float64) - self.mean) / self.std) @ self.weights
        return np.asarray(1.0 / (1.0 + np.exp(-(z + self.bias))), dtype=np.float64)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, std=self.std, weights=self.weights, bias=self.bias)

    @classmethod
    def load(cls, path: Path) -> ShotClassifier:
        with np.load(path) as z:
            return cls(z["mean"], z["std"], z["weights"], float(z["bias"]))


def blocked_cv_errors(
    features: FloatArray, labelled: dict[int, bool], folds: int, l2: float, iters: int
) -> list[int]:
    """Seconds misclassified when each contiguous block of labels is held out in turn."""
    ts = np.array(sorted(labelled))
    ys = np.array([labelled[t] for t in ts])
    wrong: list[int] = []
    for k in range(folds):
        test = np.zeros(len(ts), bool)
        test[k * len(ts) // folds : (k + 1) * len(ts) // folds] = True
        clf = ShotClassifier.fit(features[ts[~test]], list(ys[~test]), l2, iters)
        pred = clf.prob(features[ts[test]]) > 0.5
        wrong += [int(t) for t in ts[test][pred != ys[test]]]
    return wrong


def live_mask(
    p_main: Sequence[float], segs: Iterable[Segment], wipes: Iterable[Wipe], threshold: float
) -> NDArray[np.bool_]:
    """Per second (index = s): main camera and not inside a wipe or a replay (a frame at t is
    out when start - 1 < t < end)."""
    live = np.asarray(p_main, dtype=np.float64) > threshold
    n = len(live)
    for seg in segs:
        if seg.replay:
            live[max(0, int(np.floor(seg.start))) : min(n, int(np.ceil(seg.end)))] = False
    for w in wipes:
        live[max(0, int(np.floor(w.start))) : min(n, int(np.ceil(w.end)))] = False
    return live


def stretches(live: Sequence[bool], max_gap: int, min_len: int) -> list[tuple[int, int]]:
    """Runs of live seconds as (first, last + 1), bridging gaps of up to `max_gap` s; runs
    shorter than `min_len` s are dropped."""
    runs: list[list[int]] = []
    for t, v in enumerate(live):
        if not v:
            continue
        if runs and t - runs[-1][1] <= max_gap:
            runs[-1][1] = t + 1
        else:
            runs.append([t, t + 1])
    return [(a, b) for a, b in runs if b - a >= min_len]


def point_stretches(
    points: Sequence[Point], runs: Sequence[tuple[int, int]]
) -> list[list[tuple[int, int]]]:
    """For each point, the runs (clipped) between its previous score change and its own."""
    out: list[list[tuple[int, int]]] = []
    prev = 0.0
    for p in points:
        lo, hi = prev, p.score_change_s
        mine = [(max(a, int(np.ceil(lo))), min(b, int(np.floor(hi)) + 1)) for a, b in runs]
        out.append([(a, b) for a, b in mine if b > a and a < hi and b > lo])
        prev = hi
    return out


def frame_features(  # pragma: no cover - needs torchvision weights
    frames: NDArray[np.uint8], device: str, batch: int = 64
) -> FloatArray:
    """ResNet-18 (ImageNet, torchvision BSD) global-pool features of BGR uint8 frames."""
    import torch
    import torchvision

    model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for s in range(0, len(frames), batch):
            rgb = np.ascontiguousarray(np.asarray(frames[s : s + batch])[..., ::-1])
            x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255.0
            out.append(model(((x - mean) / std).to(device)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


UNCLEAR = "rally window unclear: check"
NO_MAIN = "no main-camera footage: check"


def apply_shots(
    report: dict[str, Any], p_main: Sequence[float], cfg: BroadcastConfig
) -> dict[str, Any]:
    """`points.json` with each point's live stretches (`live`, s) and its rally window moved to
    the longest one. A point without main-camera footage keeps its wipe-based window, flagged."""
    from footvision.broadcast.points import note_he, segments

    wipes = [Wipe(w["start"], w["end"]) for w in report["wipes"]]
    live = live_mask(p_main, segments(wipes, cfg), wipes, cfg.shot_threshold)
    runs = stretches([bool(v) for v in live], cfg.shot_max_gap_s, cfg.shot_min_s)
    points = [Point.from_report(p) for p in report["points"]]
    out = []
    for raw, p, mine in zip(report["points"], points, point_stretches(points, runs), strict=True):
        notes = [n for n in p.note.split("; ") if n and n not in (UNCLEAR, NO_MAIN)]
        start, end = raw["rally_start_s"], raw["rally_end_s"]
        if mine:
            a, b = max(mine, key=lambda r: (r[1] - r[0], r[0]))
            start, end = float(a), float(b)
            if not cfg.rally_check_min_s <= end - start <= cfg.rally_check_max_s:
                notes.append(UNCLEAR)
        else:
            notes.append(NO_MAIN)
        note = "; ".join(notes)
        out.append({**raw, "rally_start_s": start, "rally_end_s": end, "live": mine,
                    "note": note, "note_he": note_he(note)})  # fmt: skip
    return {**report, "points": out, "flagged": sum(1 for p in out if p["note"]),
            "rally_windows": "main camera (ADR-0036)"}  # fmt: skip
