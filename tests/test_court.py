"""Court calibration math against a synthetic camera with known geometry."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from footvision.court import (
    CourtClicks,
    apply_h,
    backproject_to_height,
    backproject_to_net_plane,
    calibrate,
    court_corners_m,
)

W, H = 1920, 1080
S = 8.5
NET_H = 2.2


CAM_HEIGHT = 2.2  # tripod at net height: the ill-conditioned case for a z-plane check


def _camera(height: float = CAM_HEIGHT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phone on a tripod 5 m behind the near baseline, centred, looking down the court."""
    f = 1000.0
    k = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    center = np.array([S / 2, -5.0, height])
    target = np.array([S / 2, S * 1.2, 0.0])
    fwd = (target - center) / np.linalg.norm(target - center)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    r = np.vstack([right, down, fwd])
    t = -r @ center
    rvec, _ = cv2.Rodrigues(r)
    return k, rvec, t


def _project(pts3: np.ndarray, height: float = CAM_HEIGHT) -> list[tuple[float, float]]:
    k, rvec, t = _camera(height)
    img, _ = cv2.projectPoints(pts3.astype(np.float64), rvec, t, k, np.zeros(5))
    return [(float(p[0]), float(p[1])) for p in img.reshape(-1, 2)]


def _clicks(net_shift_px: float = 0.0, height: float = CAM_HEIGHT) -> CourtClicks:
    corners3 = np.hstack([court_corners_m(S), np.zeros((4, 1))])
    # Net posts stand 0.5 m outside the sidelines.
    net3 = np.array([[-0.5, S, NET_H], [S + 0.5, S, NET_H]])
    net = [(x, y + net_shift_px) for x, y in _project(net3, height)]
    corners = _project(corners3, height)
    assert all(0 <= x < W and 0 <= y < H for x, y in corners + net), "test camera must see court"
    return CourtClicks(
        frame_index=0, image_size=(W, H), size_m=S, corners_px=corners, net_top_px=net
    )


def test_homography_maps_corners_exactly() -> None:
    cal = calibrate(_clicks(), NET_H)
    mapped = apply_h(cal.h(), np.asarray(cal.corners_px))
    np.testing.assert_allclose(mapped, court_corners_m(S), atol=1e-6)
    assert cal.length_m == 2 * S


@pytest.mark.parametrize("height", [1.6, CAM_HEIGHT, 3.0])
def test_camera_recovered_and_net_check_passes(height: float) -> None:
    cal = calibrate(_clicks(height=height), NET_H)
    assert cal.camera is not None
    assert cal.camera.K[0][0] == pytest.approx(1000.0, rel=0.02)
    assert cal.net_check.method == "camera_pose"
    assert cal.net_check.ok
    assert cal.net_check.max_error_m < 0.02


def test_net_check_fails_on_bad_net_clicks() -> None:
    cal = calibrate(_clicks(net_shift_px=-30.0), NET_H)
    assert not cal.net_check.ok
    assert cal.net_check.max_error_m > 0.30


def test_naive_homography_check_would_be_wrong() -> None:
    """Why ADR-0006 exists: pushing net-top clicks through H lands metres past the net."""
    cal = calibrate(_clicks(), NET_H)
    mapped = apply_h(cal.h(), np.asarray(cal.net_top_px))
    assert np.all(np.abs(mapped[:, 1] - S) > 1.0)


def test_wrong_court_size_is_only_a_scale_error() -> None:
    """Known limit (ADR-0006): a wrong size choice rescales the whole scene, so the net top
    is off by only ~size ratio x net height (13 cm for 8 vs 8.5 m) and the check passes.
    The size must be chosen correctly in the calibration screen."""
    clicks = _clicks().model_copy(update={"size_m": 8.0})  # real court is 8.5 m
    check = calibrate(clicks, NET_H).net_check
    assert check.max_error_m == pytest.approx(NET_H * (1 - 8.0 / 8.5), abs=0.01)


def test_backproject_ground_point() -> None:
    cal = calibrate(_clicks(), NET_H)
    assert cal.camera is not None
    p = _project(np.array([[2.0, 3.0, 0.0]]))[0]
    np.testing.assert_allclose(backproject_to_height(cal.camera, p, 0.0)[:2], [2.0, 3.0], atol=0.02)
    net_pt = _project(np.array([[1.0, S, 1.5]]))[0]
    np.testing.assert_allclose(
        backproject_to_net_plane(cal.camera, net_pt, S), [1.0, S, 1.5], atol=1e-3
    )


def test_clicks_validation() -> None:
    with pytest.raises(ValueError):
        CourtClicks(
            frame_index=0,
            image_size=(W, H),
            size_m=10,
            corners_px=[(0, 0)] * 4,
            net_top_px=[(0, 0)] * 2,
        )
    with pytest.raises(ValueError):
        CourtClicks(
            frame_index=0,
            image_size=(W, H),
            size_m=8,
            corners_px=[(0, 0)] * 3,
            net_top_px=[(0, 0)] * 2,
        )
