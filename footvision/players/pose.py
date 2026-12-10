"""2-D pose (spec "Players" step 6): RTMPose, 17 COCO keypoints with confidence.

`rtmlib` (Apache-2.0, `[pose]` extra) runs the RTMPose ONNX export on onnxruntime. The
estimator is behind a small protocol so tests use synthetic skeletons.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# model -> (width, height) input size of the published body7 exports
RTMPOSE_INPUT = {"rtmpose-s": (192, 256), "rtmpose-m": (192, 256), "rtmpose-x": (288, 384)}

# COCO-17 keypoint indices
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16
HEAD = (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)


class PoseEstimator(Protocol):
    def __call__(self, image: NDArray[np.uint8], boxes: Sequence[Sequence[float]]) -> FloatArray:
        """(N, 17, 3) keypoints (x, y, conf) in image pixels, one per xyxy box."""
        ...


class RTMPoseEstimator:
    def __init__(self, model: str, weights: Path) -> None:
        try:
            from rtmlib import RTMPose
        except ImportError as exc:  # pragma: no cover - depends on installed extras
            raise RuntimeError("rtmlib is not installed; run `uv sync --extra pose`") from exc
        self._model: Any = RTMPose(
            str(weights),
            model_input_size=RTMPOSE_INPUT[model],
            backend="onnxruntime",
            device="cpu",
        )

    def __call__(self, image: NDArray[np.uint8], boxes: Sequence[Sequence[float]]) -> FloatArray:
        if not boxes:
            return np.zeros((0, 17, 3))
        kps, scores = self._model(image, bboxes=[list(map(float, b)) for b in boxes])
        kps = np.asarray(kps, dtype=np.float64).reshape(-1, 17, 2)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1, 17, 1)
        # rtmlib's SimCC scores are not bounded to [0, 1]; squash them for a common scale.
        return np.concatenate([kps, np.clip(scores, 0.0, 1.0)], axis=2)
