"""Court geometry: homography from the 4 clicked corners, camera pose, and the net check.

Court coordinates (metres), interpreting the spec (DECISIONS.md ADR-0005):
the court is two square halves of side S (`court.size_m`), so the full court is S x 2S.
Origin is the near-left corner (closest to the camera), x runs across the court width,
y runs along its length away from the camera, and the net is at y = S (= L/2).
Team A plays on the near side (y < S).

H maps the image plane to the sand plane, so it is only correct for points on the sand
(player feet, ball bounces). The net-top points are 2.2 m above the sand, so pushing them
through H lands metres past the net. The net check instead estimates a camera pose from the
4 corners, intersects the ray through each clicked net-top pixel with the vertical net plane
(y = S) and compares the height there with `court.net_height_m` (ADR-0006). Intersecting with
the horizontal plane z = net_height would be ill-conditioned: tripods stand at about net
height, where those rays are nearly parallel to that plane.
"""

from __future__ import annotations

from typing import Annotated, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

# Spec: a net reprojection error above 30 cm sends the user back to fix the clicks.
NET_CHECK_MAX_ERROR_M = 0.30

CORNER_ORDER = ("near_left", "near_right", "far_right", "far_left")
NET_ORDER = ("net_left_top", "net_right_top")

Point = tuple[float, float]
FloatArray = NDArray[np.float64]


class CourtClicks(BaseModel):
    """What the user clicked (the manual input of the `court` stage)."""

    model_config = ConfigDict(extra="forbid")
    frame_index: int = Field(ge=0)
    image_size: tuple[int, int]  # width, height
    size_m: float = Field(ge=8.0, le=9.0)
    corners_px: Annotated[list[Point], Field(min_length=4, max_length=4)]
    net_top_px: Annotated[list[Point], Field(min_length=2, max_length=2)]


class CameraModel(BaseModel):
    K: list[list[float]]
    rvec: list[float]
    tvec: list[float]
    corner_rmse_px: float


class NetCheck(BaseModel):
    method: Literal["camera_pose", "homography_only"]
    errors_m: list[float]
    max_error_m: float
    threshold_m: float
    ok: bool


class Calibration(BaseModel):
    size_m: float
    length_m: float
    net_height_m: float
    frame_index: int
    image_size: tuple[int, int]
    corners_px: list[Point]
    net_top_px: list[Point]
    H: list[list[float]]  # image px -> court m
    H_inv: list[list[float]]  # court m -> image px
    camera: CameraModel | None
    net_check: NetCheck

    def h(self) -> FloatArray:
        return np.asarray(self.H, dtype=np.float64)

    def h_inv(self) -> FloatArray:
        return np.asarray(self.H_inv, dtype=np.float64)


def court_corners_m(size_m: float) -> FloatArray:
    s = size_m
    return np.array([[0.0, 0.0], [s, 0.0], [s, 2 * s], [0.0, 2 * s]], dtype=np.float64)


def compute_homography(corners_px: list[Point], size_m: float) -> FloatArray:
    src = np.asarray(corners_px, dtype=np.float64)
    h, _ = cv2.findHomography(src, court_corners_m(size_m), 0)
    if h is None:
        raise ValueError("degenerate corner clicks: cannot compute a homography")
    return np.asarray(h, dtype=np.float64)


def apply_h(h: FloatArray, pts: FloatArray) -> FloatArray:
    """Apply a 3x3 homography to an (N, 2) array."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return np.asarray(cv2.perspectiveTransform(pts, h), dtype=np.float64).reshape(-1, 2)


def estimate_camera(
    corners_px: list[Point], size_m: float, image_size: tuple[int, int]
) -> CameraModel | None:
    """Pinhole pose from the 4 coplanar corners (principal point at the image centre,
    square pixels, no distortion; focal length, rotation and translation are solved)."""
    w, h = image_size
    obj = np.hstack([court_corners_m(size_m), np.zeros((4, 1))]).astype(np.float32)
    img = np.asarray(corners_px, dtype=np.float32)
    k0 = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_PRINCIPAL_POINT
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K1
        | cv2.CALIB_FIX_K2
        | cv2.CALIB_FIX_K3
    )
    try:
        rms, k, _dist, rvecs, tvecs = cv2.calibrateCamera(
            [obj], [img], (w, h), k0, np.zeros(5), flags=flags
        )
    except cv2.error:
        return None
    if not np.isfinite(rms) or k[0, 0] <= 0:
        return None
    return CameraModel(
        K=np.asarray(k).tolist(),
        rvec=np.asarray(rvecs[0]).ravel().tolist(),
        tvec=np.asarray(tvecs[0]).ravel().tolist(),
        corner_rmse_px=float(rms),
    )


def _ray(cam: CameraModel, px: Point) -> tuple[FloatArray, FloatArray, float]:
    """Camera centre, ray direction (court frame) and the sign that makes z point up."""
    k = np.asarray(cam.K, dtype=np.float64)
    r, _ = cv2.Rodrigues(np.asarray(cam.rvec, dtype=np.float64))
    center = np.asarray(-r.T @ np.asarray(cam.tvec, dtype=np.float64), dtype=np.float64)
    ray = np.asarray(r.T @ np.linalg.inv(k) @ np.array([px[0], px[1], 1.0]), dtype=np.float64)
    # The court frame is right-handed with z = cross(x, y); "up" is whichever side the camera is on.
    up = 1.0 if center[2] >= 0 else -1.0
    return center, ray, up


def backproject_to_height(cam: CameraModel, px: Point, z: float) -> FloatArray:
    """Intersect the ray through pixel `px` with the horizontal plane at height `z` (m).
    Returns (x, y, z) with z measured upwards."""
    center, ray, up = _ray(cam, px)
    if abs(ray[2]) < 1e-12:
        raise ValueError("camera ray parallel to the plane")
    s = (up * z - center[2]) / ray[2]
    p = center + s * ray
    return np.array([p[0], p[1], up * p[2]], dtype=np.float64)


def backproject_to_net_plane(cam: CameraModel, px: Point, net_y: float) -> FloatArray:
    """Intersect the ray through pixel `px` with the vertical net plane y = `net_y`.
    Returns (x, y, z) with z measured upwards."""
    center, ray, up = _ray(cam, px)
    if abs(ray[1]) < 1e-12:
        raise ValueError("camera ray parallel to the net plane")
    s = (net_y - center[1]) / ray[1]
    if s <= 0:
        raise ValueError("net plane is behind the camera")
    p = center + s * ray
    return np.array([p[0], p[1], up * p[2]], dtype=np.float64)


def project_court_point(cam: CameraModel, x: float, y: float, z: float) -> Point:
    """Project a court point (metres, z up) into the image."""
    r, _ = cv2.Rodrigues(np.asarray(cam.rvec, dtype=np.float64))
    t = np.asarray(cam.tvec, dtype=np.float64)
    center = -r.T @ t
    z_signed = z if center[2] >= 0 else -z
    pts, _ = cv2.projectPoints(
        np.array([[x, y, z_signed]], dtype=np.float64),
        np.asarray(cam.rvec, dtype=np.float64),
        t,
        np.asarray(cam.K, dtype=np.float64),
        np.zeros(5),
    )
    return float(pts[0, 0, 0]), float(pts[0, 0, 1])


def net_check(
    h: FloatArray, cam: CameraModel | None, clicks: CourtClicks, net_height_m: float
) -> NetCheck:
    """Per clicked net-top point, its distance (m) from where the calibration puts the net top:
    |height on the net plane - net_height| with a camera pose, else |y_H - S| (biased)."""
    s = clicks.size_m
    if cam is not None:
        errors = [
            abs(float(backproject_to_net_plane(cam, p, s)[2]) - net_height_m)
            for p in clicks.net_top_px
        ]
        method: Literal["camera_pose", "homography_only"] = "camera_pose"
    else:
        # Fallback: biased, because the net tops are not on the sand plane.
        mapped = apply_h(h, np.asarray(clicks.net_top_px))
        errors = [abs(float(m[1]) - s) for m in mapped]
        method = "homography_only"
    worst = max(errors)
    return NetCheck(
        method=method,
        errors_m=[round(e, 4) for e in errors],
        max_error_m=round(worst, 4),
        threshold_m=NET_CHECK_MAX_ERROR_M,
        ok=worst <= NET_CHECK_MAX_ERROR_M,
    )


def calibrate(clicks: CourtClicks, net_height_m: float) -> Calibration:
    h = compute_homography(clicks.corners_px, clicks.size_m)
    cam = estimate_camera(clicks.corners_px, clicks.size_m, clicks.image_size)
    check = net_check(h, cam, clicks, net_height_m)
    return Calibration(
        size_m=clicks.size_m,
        length_m=2 * clicks.size_m,
        net_height_m=net_height_m,
        frame_index=clicks.frame_index,
        image_size=clicks.image_size,
        corners_px=list(clicks.corners_px),
        net_top_px=list(clicks.net_top_px),
        H=h.tolist(),
        H_inv=np.linalg.inv(h).tolist(),
        camera=cam,
        net_check=check,
    )


# ----------------------------------------------------------------------------- per-frame mapping
class CourtMapper:
    """Image -> court mapping that follows camera motion.

    `checks` are (frame, A) pairs from the `motion` stage, where A (3x3) maps image
    coordinates at that frame back to the calibration frame. Frames before the first check,
    or with A = None (no reliable estimate), use the calibration H unchanged.
    """

    def __init__(
        self,
        cal: Calibration,
        checks: list[tuple[int, FloatArray | None]] | None = None,
        h0: FloatArray | None = None,
    ):
        self.cal = cal
        self.h0 = cal.h() if h0 is None else h0
        self._checks = list(checks or [])
        pairs = sorted(self._checks, key=lambda c: c[0])
        self._frames = np.array([f for f, _ in pairs], dtype=np.int64)
        self._hs = [self.h0 if a is None else self.h0 @ a for _, a in pairs]

    def h_at(self, frame: int) -> FloatArray:
        if not len(self._frames):
            return self.h0
        i = int(np.searchsorted(self._frames, frame, side="right")) - 1
        return self.h0 if i < 0 else self._hs[i]

    def _groups(self, frames: NDArray[np.int64]) -> list[tuple[FloatArray, NDArray[np.bool_]]]:
        """(H, mask) for each run of frames that share one homography."""
        frames = np.asarray(frames, dtype=np.int64)
        idx = (
            np.searchsorted(self._frames, frames, side="right") - 1
            if len(self._frames)
            else np.full(len(frames), -1)
        )
        return [(self.h0 if i < 0 else self._hs[int(i)], idx == i) for i in np.unique(idx)]

    def to_court(self, frames: NDArray[np.int64], pts: FloatArray) -> FloatArray:
        """Map (N, 2) image points observed at `frames` (N,) to court metres; NaN stays NaN."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        out = np.full_like(pts, np.nan)
        if not len(pts):
            return out
        ok = np.isfinite(pts).all(axis=1)
        for h, grp in self._groups(frames):
            sel = grp & ok
            if sel.any():
                out[sel] = apply_h(h, pts[sel])
        return out

    def px_per_metre(self, frames: NDArray[np.int64], xy: FloatArray) -> FloatArray:
        """Image length (px) of 1 m across the court at court points `xy` (N, 2).

        Converts image speeds to m/s for objects at that depth (lateral and vertical motion
        scale alike under a pinhole camera). NaN where `xy` is NaN.
        """
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        out = np.full(len(xy), np.nan)
        if not len(xy):
            return out
        ok = np.isfinite(xy).all(axis=1)
        half = np.array([0.5, 0.0])
        for h, grp in self._groups(frames):
            sel = grp & ok
            if sel.any():
                h_inv = np.asarray(np.linalg.inv(h), dtype=np.float64)
                a = apply_h(h_inv, xy[sel] - half)
                b = apply_h(h_inv, xy[sel] + half)
                out[sel] = np.linalg.norm(b - a, axis=1)
        return out

    def to_court_point(self, frame: int, px: Point) -> Point:
        x, y = apply_h(self.h_at(frame), np.array([px], dtype=np.float64))[0]
        return float(x), float(y)

    def at_height(self, z: float) -> CourtMapper:
        """Mapper for points `z` metres above the sand (e.g. the ball centre at landing).

        H maps the ground plane; a point above it maps too far from the camera (11 cm of
        ball radius is ~0.7 m of error at the far baseline). With a camera pose the plane
        z is mapped exactly; without one this falls back to the ground plane.
        """
        return CourtMapper(self.cal, self._checks, height_homography(self.cal, z))


def height_homography(cal: Calibration, z: float) -> FloatArray:
    """Image -> court (x, y) homography for the horizontal plane at height `z` (m)."""
    if cal.camera is None or z == 0.0:
        return cal.h()
    cam = cal.camera
    k = np.asarray(cam.K, dtype=np.float64)
    rvec = np.asarray(cam.rvec, dtype=np.float64)
    tvec = np.asarray(cam.tvec, dtype=np.float64)
    r, _ = cv2.Rodrigues(rvec)
    up = 1.0 if (-r.T @ tvec)[2] >= 0 else -1.0
    corners = court_corners_m(cal.size_m)
    pts3 = np.hstack([corners, np.full((4, 1), up * z)])
    img, _ = cv2.projectPoints(pts3, rvec, tvec, k, np.zeros(5))
    h = cv2.getPerspectiveTransform(
        img.reshape(-1, 2).astype(np.float32), corners.astype(np.float32)
    )
    return np.asarray(h, dtype=np.float64)


def court_polygon_px(cal: Calibration, margin_m: float = 0.0) -> FloatArray:
    """Court outline (with an outward margin) in calibration-frame image pixels."""
    s, m = cal.size_m, margin_m
    pts = np.array([[-m, -m], [s + m, -m], [s + m, 2 * s + m], [-m, 2 * s + m]], dtype=float)
    return apply_h(cal.h_inv(), pts)


def inside_court(xy: FloatArray, size_m: float, margin_m: float = 0.0) -> NDArray[np.bool_]:
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    return (
        (x >= -margin_m)
        & (x <= size_m + margin_m)
        & (y >= -margin_m)
        & (y <= 2 * size_m + margin_m)
    )


def _seg_dist(p: FloatArray, a: FloatArray, b: FloatArray) -> FloatArray:
    ab = b - a
    t = np.clip(((p - a) @ ab) / float(ab @ ab), 0.0, 1.0)
    return np.asarray(np.linalg.norm(p - (a + t[:, None] * ab), axis=1), dtype=np.float64)


def distance_to_lines(xy: FloatArray, size_m: float) -> FloatArray:
    """Distance (m) from each court point to the nearest court boundary line segment."""
    p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    c = court_corners_m(size_m)
    d = [_seg_dist(p, c[i], c[(i + 1) % 4]) for i in range(4)]
    return np.asarray(np.min(np.stack(d, axis=1), axis=1), dtype=np.float64)
