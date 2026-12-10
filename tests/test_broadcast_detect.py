from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from footvision.broadcast.detect import boxes, detect_frames, mask_frame

Image = NDArray[np.uint8]


def test_mask_frame_scales_boxes_and_copies() -> None:
    frame = np.full((10, 20, 3), 200, np.uint8)
    out = mask_frame(frame, [(10, 0, 20, 4)], (0.5, 0.5))
    assert (out[0:2, 5:10] == 0).all() and out[2:, :].min() == 200 and out[:, :5].min() == 200
    assert frame.min() == 200


def test_boxes_best_first_and_capped() -> None:
    xyxy = np.array([[0, 0, 1, 1], [2, 2, 3, 3], [4, 4, 5, 5]], np.float64)
    conf = np.array([0.2, 0.9, 0.5])
    assert boxes(xyxy, conf, 2) == [[2.0, 2.0, 3.0, 3.0, 0.9], [4.0, 4.0, 5.0, 5.0, 0.5]]


def test_detect_frames_batches_and_masks() -> None:
    seen: list[int] = []

    def fake(images: Sequence[Image]) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        seen.append(len(images))
        out = []
        for im in images:
            v = float(im[0, 0, 0])  # 0 when the mask covers the corner
            out.append((np.array([[v, 0, v + 1, 1]], np.float64), np.array([0.7])))
        return out

    frames = [(k * 0.1, np.full((4, 4, 3), 9, np.uint8)) for k in range(5)]
    res = detect_frames(frames, fake, fake, [(0, 0, 1, 1)], (1.0, 1.0), batch=2, top=(3, 1))
    assert [r["t"] for r in res] == [0.0, 0.1, 0.2, 0.3, 0.4]
    assert res[0]["players"] == [[0.0, 0.0, 1.0, 1.0, 0.7]] and res[0]["ball"][0][0] == 0.0
    assert seen == [2, 2, 2, 2, 1, 1]
