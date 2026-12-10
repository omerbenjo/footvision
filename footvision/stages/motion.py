"""`motion` stage: camera-motion detection (spec "Court calibration").

Every `court.motion_check_every_frames` frames, ORB features outside the court polygon are
matched against the calibration frame. If the median displacement exceeds
`court.motion_max_shift_px` (at 1080p), the camera is considered moved: a partial affine
(image at that frame -> calibration frame) is estimated so H keeps working, and the first such
frame is reported as `needs_recalibration_from` so the user can re-click from there instead
of the system producing wrong data.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from footvision.court import Calibration, court_polygon_px
from footvision.pipeline.dag import StageContext
from footvision.stages.base import BaseStage, write_json
from footvision.stages.common import load_calibration, px_scale
from footvision.stages.probe import load_probe

log = logging.getLogger(__name__)

MIN_MATCHES = 20
ORB_FEATURES = 1500
COURT_MASK_MARGIN_M = 1.5


@dataclass
class MotionCheck:
    frame: int
    matches: int
    median_shift_px: float | None
    moved: bool
    to_reference: list[list[float]] | None  # 3x3, image at `frame` -> calibration frame


def static_mask(shape: tuple[int, int], cal: Calibration) -> NDArray[np.uint8]:
    """255 outside the court (plus margin), where the scene should be static."""
    mask = np.full(shape, 255, dtype=np.uint8)
    poly = np.round(court_polygon_px(cal, COURT_MASK_MARGIN_M)).astype(np.int32)
    cv2.fillPoly(mask, [poly], 0)
    return mask


def compare(
    orb: cv2.ORB,
    matcher: cv2.BFMatcher,
    ref: tuple[Any, Any],
    gray: NDArray[np.uint8],
    mask: NDArray[np.uint8],
) -> tuple[int, float | None, NDArray[np.float64] | None]:
    """(n matches, median shift px, 3x3 affine image->reference) for one frame."""
    kp_ref, des_ref = ref
    kp, des = orb.detectAndCompute(gray, mask)
    if des is None or des_ref is None or len(kp) < MIN_MATCHES:
        return 0, None, None
    matches = matcher.match(des, des_ref)
    if len(matches) < MIN_MATCHES:
        return len(matches), None, None
    src = np.array([kp[m.queryIdx].pt for m in matches], dtype=np.float32)
    dst = np.array([kp_ref[m.trainIdx].pt for m in matches], dtype=np.float32)
    affine, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC)
    if affine is None or inliers is None or int(inliers.sum()) < MIN_MATCHES:
        return len(matches), None, None
    keep = inliers.ravel().astype(bool)
    shift = float(np.median(np.linalg.norm(src[keep] - dst[keep], axis=1)))
    a = np.vstack([affine, [0.0, 0.0, 1.0]]).astype(np.float64)
    return int(keep.sum()), shift, a


def detect_motion(
    video: Path, cal: Calibration, every: int, max_shift_px: float
) -> list[MotionCheck]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"cannot open {video}")
    orb = cv2.ORB.create(ORB_FEATURES)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    checks: list[MotionCheck] = []
    ref: tuple[Any, Any] | None = None
    mask: NDArray[np.uint8] | None = None
    idx = 0
    try:
        while True:
            want = idx == cal.frame_index or (idx % every == 0)
            ok = cap.grab()
            if not ok:
                break
            if want:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                gray = np.asarray(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
                if mask is None:
                    mask = static_mask(gray.shape[:2], cal)
                if ref is None and idx >= cal.frame_index:
                    kp, des = orb.detectAndCompute(gray, mask)
                    ref = (kp, des)
                if ref is not None and idx % every == 0:
                    n, shift, a = compare(orb, matcher, ref, gray, mask)
                    moved = shift is not None and shift > max_shift_px
                    checks.append(
                        MotionCheck(
                            frame=idx,
                            matches=n,
                            median_shift_px=None if shift is None else round(shift, 2),
                            moved=moved,
                            to_reference=a.tolist() if (moved and a is not None) else None,
                        )
                    )
            idx += 1
    finally:
        cap.release()
    return checks


class MotionStage(BaseStage):
    name = "motion"
    inputs = ("probe", "court")
    config_sections = ("court",)
    code_version = "1"
    phase = 2

    def run(self, ctx: StageContext) -> Path:
        probe = load_probe(ctx.inputs["probe"])
        cal = load_calibration(ctx.inputs["court"])
        cfg = ctx.config.court
        limit = cfg.motion_max_shift_px * px_scale(probe.height)
        checks = detect_motion(ctx.video.path, cal, cfg.motion_check_every_frames, limit)
        moved = [c.frame for c in checks if c.moved]
        unreliable = [c.frame for c in checks if c.median_shift_px is None]
        if moved:
            log.warning(
                "camera moved from frame %d (%.1f s): re-calibrate from there",
                moved[0],
                moved[0] / probe.fps,
            )
        return write_json(
            ctx.out_dir / "motion.json",
            {
                "threshold_px": round(limit, 3),
                "every_frames": cfg.motion_check_every_frames,
                "needs_recalibration_from": moved[0] if moved else None,
                "moved_frames": moved,
                "unreliable_frames": unreliable,
                "checks": [c.__dict__ for c in checks],
            },
        )
