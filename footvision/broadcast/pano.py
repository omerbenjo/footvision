"""Frames of the main camera mapped to one reference frame, and from it to the court (ADR-0038).

The main camera stands on a fixed tripod and only pans and zooms, so any two of its frames
are related by a homography. The stands, the stage and the posts don't move and give
plenty of SIFT matches. So:
1. **Seconds:** one frame per live second is registered to a reference second, directly or
   through the previous second (RANSAC homography).
2. **Frames:** each detection frame (10 fps) is registered to the nearest registered second,
   else to the previous frame.
3. **Court:** the registered seconds are averaged into a panorama of the whole court. The
   court corners are marked on it once per match (`court.json`), which gives one homography
   from the reference frame to the court.

All registration works on 960x540 frames with the layout's overlays masked out.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from footvision.config import Box

FloatArray = NDArray[np.float64]
Image = NDArray[np.uint8]
SIZE = (960, 540)


@dataclass(frozen=True)
class Features:
    points: NDArray[np.float32]
    desc: NDArray[np.float32] | None


def overlay_mask(masks: Iterable[Box], frame_size: tuple[int, int]) -> Image:
    """255 where features may be taken, 0 under the layout's overlays (scaled to 960x540)."""
    sx, sy = SIZE[0] / frame_size[0], SIZE[1] / frame_size[1]
    m = np.full((SIZE[1], SIZE[0]), 255, np.uint8)
    for x1, y1, x2, y2 in masks:
        m[int(y1 * sy) : int(np.ceil(y2 * sy)), int(x1 * sx) : int(np.ceil(x2 * sx))] = 0
    return m


def plausible(h: FloatArray, min_area: float = 0.1, max_area: float = 10.0) -> bool:
    """A pan/zoom homography keeps the frame convex and of a sane size."""
    import cv2

    c = apply(h, [(0, 0), (SIZE[0], 0), (SIZE[0], SIZE[1]), (0, SIZE[1])]).astype(np.float32)
    if not np.isfinite(c).all():
        return False
    area = SIZE[0] * SIZE[1]
    return bool(
        min_area * area < cv2.contourArea(c) < max_area * area
        and cv2.isContourConvex(c.astype(np.float32))
    )


class Registrar:  # pragma: no cover - thin OpenCV wrapper, exercised on real footage
    def __init__(self, mask: Image, n_features: int, ratio: float, ransac_px: float,
                 min_inliers: int) -> None:  # fmt: skip
        import cv2

        self.cv2 = cv2
        self.sift = cv2.SIFT_create(n_features)  # type: ignore[attr-defined]
        self.bf = cv2.BFMatcher()
        self.mask, self.ratio, self.ransac_px, self.min_inliers = (
            mask,
            ratio,
            ransac_px,
            min_inliers,
        )

    def features(self, grey: Image) -> Features:
        k, d = self.sift.detectAndCompute(grey, self.mask)
        return Features(np.array([p.pt for p in k], np.float32).reshape(-1, 2), d)

    def match(self, a: Features, b: Features) -> FloatArray | None:
        """Homography a -> b, or None if too few inliers or implausible."""
        if a.desc is None or b.desc is None or len(a.points) < 10 or len(b.points) < 10:
            return None
        pairs = self.bf.knnMatch(a.desc, b.desc, k=2)
        good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < self.ratio * m[1].distance]
        if len(good) < 12:
            return None
        src = a.points[[g.queryIdx for g in good]]
        dst = b.points[[g.trainIdx for g in good]]
        h, inl = self.cv2.findHomography(src, dst, self.cv2.RANSAC, self.ransac_px)
        if h is None or int(inl.sum()) < self.min_inliers:
            return None
        h64 = np.asarray(h, np.float64)
        return h64 if plausible(h64) else None


def register_seconds(
    runs: Sequence[tuple[int, int]],
    ref: int,
    feats: Callable[[int], Features | None],
    match: Callable[[Features, Features], FloatArray | None],
    max_keyframes: int = 40,
) -> dict[int, FloatArray]:
    """Second -> homography to the reference second, for every second of the runs that could
    be registered: directly, else through the previous second, else through a recent
    keyframe (a second registered indirectly)."""
    ref_f = feats(ref)
    if ref_f is None:
        raise ValueError(f"no features in reference second {ref}")
    out: dict[int, FloatArray] = {ref: np.eye(3)}
    keyframes: list[tuple[int, Features]] = []
    for a, b in runs:
        prev: tuple[int, Features] | None = None
        for s in range(a, b):
            f = feats(s)
            if f is None:
                prev = None
                continue
            h = match(f, ref_f)
            direct = h is not None
            if h is None and prev is not None:
                hp = match(f, prev[1])
                h = None if hp is None else out[prev[0]] @ hp
            if h is None:
                for k, kf in reversed(keyframes[-max_keyframes:]):
                    hk = match(f, kf)
                    if hk is not None:
                        h = out[k] @ hk
                        break
            if h is None:
                prev = None
                continue
            out[s] = h
            if not direct and (not keyframes or s - keyframes[-1][0] >= 3):
                keyframes.append((s, f))
            prev = (s, f)
    return out


def register_frames(
    frames: Iterable[tuple[float, Image]],
    seconds: dict[int, FloatArray],
    sec_feats: Callable[[int], Features],
    feats: Callable[[Image], Features],
    match: Callable[[Features, Features], FloatArray | None],
) -> tuple[list[float], list[FloatArray | None]]:
    """Per frame: homography to the reference second through the nearest registered second,
    else through the previous frame (frames of one live stretch, in order)."""
    ts: list[float] = []
    hs: list[FloatArray | None] = []
    prev: tuple[Features, FloatArray] | None = None
    for t, grey in frames:
        f = feats(grey)
        h: FloatArray | None = None
        for s in sorted({int(np.floor(t)), int(np.ceil(t))}, key=lambda s: abs(s - t)):
            if s in seconds:
                hs_ = match(f, sec_feats(s))
                if hs_ is not None:
                    h = seconds[s] @ hs_
                    break
        if h is None and prev is not None:
            hp = match(f, prev[0])
            h = None if hp is None else prev[1] @ hp
        ts.append(t)
        hs.append(h)
        prev = (f, h) if h is not None else None
    return ts, hs


def court_from_corners(corners_ref: Sequence[tuple[float, float]]) -> FloatArray:
    """Reference-frame pixels -> court units, from the corners near-left, near-right,
    far-right, far-left (court: x in [-1, 1] along the length, y in [0, 1] across)."""
    import cv2

    court = np.array([[-1, 0], [1, 0], [1, 1], [-1, 1]], np.float32)
    src = np.array(corners_ref, np.float32)
    return np.asarray(cv2.getPerspectiveTransform(src, court), np.float64)


def read_image(path: Path, grey: bool = False) -> Image:  # pragma: no cover - file I/O
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if grey else cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return np.asarray(img, np.uint8)


def apply(h: Any, pts: Any) -> FloatArray:
    """Homography applied to (n, 2) points."""
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    q = np.column_stack([p, np.ones(len(p))]) @ np.asarray(h, np.float64).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(q[:, :2] / q[:, 2:3], np.float64)


def save_frames(path: Path, ts: Sequence[float], hs: Sequence[FloatArray | None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array([np.full((3, 3), np.nan) if h is None else h for h in hs]).reshape(-1, 3, 3)
    np.savez(path, t=np.array(ts, np.float64), H=arr)


def load_frames(path: Path) -> dict[float, FloatArray]:
    with np.load(path) as z:
        return {round(float(t), 1): h for t, h in zip(z["t"], z["H"], strict=True)
                if not np.isnan(h).any()}  # fmt: skip


def save_seconds(path: Path, ref: int, hs: dict[int, FloatArray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(hs)
    np.savez(path, ref=ref, s=np.array(keys, np.int64),
             H=np.array([hs[k] for k in keys]).reshape(-1, 3, 3))  # fmt: skip


def load_seconds(path: Path) -> tuple[int, dict[int, FloatArray]]:
    with np.load(path) as z:
        return int(z["ref"]), {int(s): h for s, h in zip(z["s"], z["H"], strict=True)}


def canvas_of(
    hs: Iterable[FloatArray], limit: float = 3000.0
) -> tuple[FloatArray, tuple[int, int]]:
    """Translation into a canvas holding 98% of the warped frame corners, and its size."""
    corners = [(0, 0), (SIZE[0], 0), (SIZE[0], SIZE[1]), (0, SIZE[1])]
    pts = np.concatenate([apply(h, corners) for h in hs])
    lo = np.maximum(np.nanpercentile(pts, 1, axis=0), -limit)
    hi = np.minimum(np.nanpercentile(pts, 99, axis=0), limit + max(SIZE))
    t = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]], np.float64)
    return t, (int(hi[0] - lo[0]), int(hi[1] - lo[1]))


def panorama(  # pragma: no cover - OpenCV warping, exercised on real footage
    images: Iterable[tuple[Image, FloatArray]], valid: Image, t: FloatArray, size: tuple[int, int]
) -> Image:
    """Mean of the colour frames warped into the canvas (overlays left out)."""
    import cv2

    acc = np.zeros((size[1], size[0], 3), np.float64)
    cnt = np.zeros((size[1], size[0]), np.float64)
    for img, h in images:
        m = t @ h
        w = cv2.warpPerspective(valid, m, size).astype(np.float64) / 255.0
        acc += cv2.warpPerspective(img, m, size).astype(np.float64) * w[..., None]
        cnt += w
    return (acc / np.maximum(cnt, 1e-6)[..., None]).astype(np.uint8)


def frames_job(  # pragma: no cover - runs in a worker process on real footage
    job: tuple[str, str, list[list[float]], Path, Path, Image, dict[str, float]],
) -> tuple[str, int, int]:
    """One point's frames registered (worker for `broadcast pano`): key, registered, total."""
    import cv2

    from footvision.broadcast.frames import sample_frames

    key, video, live, sec_dir, out, mask, p = job
    _, seconds = load_seconds(sec_dir.parent / "seconds.npz")
    reg = Registrar(mask, int(p["features"]), p["ratio"], p["ransac_px"], int(p["min_inliers"]))
    cache: dict[int, Features] = {}

    def sec_feats(s: int) -> Features:
        if s not in cache:
            cache[s] = reg.features(read_image(sec_dir / f"{s:05d}.jpg", grey=True))
        return cache[s]

    ts: list[float] = []
    hs: list[FloatArray | None] = []
    for a, b in live:
        src = sample_frames(Path(video), p["fps"], SIZE, float(a), float(b - a))
        grey = ((round(t, 3), np.asarray(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), np.uint8))
                for t, f in src)  # fmt: skip
        t_, h_ = register_frames(grey, seconds, sec_feats, reg.features, reg.match)
        ts += t_
        hs += h_
    save_frames(out, ts, hs)
    return key, sum(h is not None for h in hs), len(hs)
