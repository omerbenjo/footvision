"""Drawing helpers shared by the calibration tool and `footvision render`."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from footvision.court import Calibration, apply_h, project_court_point
from footvision.video import Frame

GREEN = (80, 220, 80)
RED = (60, 60, 230)
YELLOW = (40, 220, 240)
WHITE = (255, 255, 255)
CYAN = (230, 200, 40)


def _pt(p: Sequence[float]) -> tuple[int, int]:
    return round(float(p[0])), round(float(p[1]))


def draw_court(frame: Frame, cal: Calibration, thickness: int = 2) -> Frame:
    """Court perimeter and net line (on the sand) projected through H^-1, plus the net top."""
    s = cal.size_m
    h_inv = cal.h_inv()
    perimeter = apply_h(h_inv, np.array([[0, 0], [s, 0], [s, 2 * s], [0, 2 * s]], dtype=float))
    cv2.polylines(
        frame, [np.round(perimeter).astype(np.int32)], True, GREEN, thickness, cv2.LINE_AA
    )
    net_ground = apply_h(h_inv, np.array([[0, s], [s, s]], dtype=float))
    cv2.line(frame, _pt(net_ground[0]), _pt(net_ground[1]), WHITE, thickness, cv2.LINE_AA)
    if cal.camera is not None:
        top = [project_court_point(cal.camera, x, s, cal.net_height_m) for x in (0.0, s)]
        cv2.line(frame, _pt(top[0]), _pt(top[1]), CYAN, thickness, cv2.LINE_AA)
    for p in cal.net_top_px:
        cv2.circle(frame, _pt(p), 6, YELLOW, 2, cv2.LINE_AA)
    return frame


def draw_label(frame: Frame, text: str, org: tuple[int, int], color: tuple[int, int, int]) -> None:
    scale = max(0.6, frame.shape[0] / 1400)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
