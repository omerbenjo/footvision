"""OpenCV click tool for court calibration (spec user-flow step 2).

Click, in order: the 4 court corners (near-left, near-right, far-right, far-left; "near" is
the baseline closest to the camera), then the 2 top ends of the net (left, right).
Keys:  1/2/3 court size 8 / 8.5 / 9 m   u undo   r reset   n/p skip +/-1 s
       Enter compute & preview (then Enter accept, e edit)   q / Esc abort
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from footvision.court import CORNER_ORDER, NET_ORDER, Calibration, CourtClicks, calibrate
from footvision.overlay import GREEN, RED, WHITE, YELLOW, draw_court, draw_label
from footvision.video import Frame, read_frame

WINDOW = "FootVision - court calibration"
SIZES = {ord("1"): 8.0, ord("2"): 8.5, ord("3"): 9.0}
LABELS = CORNER_ORDER + NET_ORDER
MAX_DISPLAY_W = 1600


def _render(frame: Frame, points: list[tuple[float, float]], size_m: float, scale: float) -> Frame:
    img = frame.copy()
    for i, (x, y) in enumerate(points):
        color = GREEN if i < 4 else YELLOW
        cv2.circle(img, (round(x), round(y)), 7, color, 2, cv2.LINE_AA)
        draw_label(img, LABELS[i], (round(x) + 10, round(y) - 10), color)
    nxt = LABELS[len(points)] if len(points) < len(LABELS) else "press Enter"
    draw_label(img, f"court {size_m:g} m (1/2/3) | next: {nxt} | u undo r reset", (20, 40), WHITE)
    if scale != 1.0:
        img = np.asarray(cv2.resize(img, None, fx=scale, fy=scale), dtype=np.uint8)
    return img


def collect_clicks(
    video: Path, size_m: float, net_height_m: float, frame_index: int = 0, fps: float = 30.0
) -> CourtClicks | None:
    """Run the interactive tool. Returns the accepted clicks, or None if aborted."""
    frame = read_frame(video, frame_index)
    h, w = frame.shape[:2]
    scale = min(1.0, MAX_DISPLAY_W / w)
    points: list[tuple[float, float]] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(LABELS):
            points.append((x / scale, y / scale))

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            cv2.imshow(WINDOW, _render(frame, points, size_m, scale))
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                return None
            if key in SIZES:
                size_m = SIZES[key]
            elif key == ord("u") and points:
                points.pop()
            elif key == ord("r"):
                points.clear()
            elif key in (ord("n"), ord("p")):
                step = round(fps) * (1 if key == ord("n") else -1)
                try:
                    frame = read_frame(video, max(0, frame_index + step))
                    frame_index = max(0, frame_index + step)
                except ValueError:
                    pass
            elif key in (13, 10) and len(points) == len(LABELS):
                clicks = CourtClicks(
                    frame_index=frame_index,
                    image_size=(w, h),
                    size_m=size_m,
                    corners_px=points[:4],
                    net_top_px=points[4:],
                )
                if _preview(frame, calibrate(clicks, net_height_m), scale):
                    return clicks
    finally:
        cv2.destroyWindow(WINDOW)


def _preview(frame: Frame, cal: Calibration, scale: float) -> bool:
    img = draw_court(frame.copy(), cal)
    check = cal.net_check
    color = GREEN if check.ok else RED
    msg = (
        f"net check ({check.method}): max error {check.max_error_m * 100:.0f} cm "
        f"(limit {check.threshold_m * 100:.0f} cm) | Enter accept, e edit"
    )
    draw_label(img, msg, (20, 40), color)
    if scale != 1.0:
        img = np.asarray(cv2.resize(img, None, fx=scale, fy=scale), dtype=np.uint8)
    while True:
        cv2.imshow(WINDOW, img)
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10):
            return True
        if key in (ord("e"), ord("u"), 27):
            return False
