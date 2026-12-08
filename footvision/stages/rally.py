"""`rally` stage: rally segmentation from ball visibility.

Phase 0 wraps the upstream streaming state machine (DEAD -> SUSTAIN -> RALLY) unchanged and
maps it onto the spec's states: upstream DEAD = IDLE/DEAD, RALLY = IN_PLAY. The spec's
SERVE_READY state (ball resting on the sand before a serve, `rally.serve_still_s`,
`rally.serve_timeout_s`) needs serve detection and is TODO(Phase 2).

`rally.dead_after_lost_s` drives upstream's `dead_frames`. The other upstream gates are not
spec config keys yet, so they are kept at upstream's tuned values (its `pipeline.yaml`) and
rescaled from 30 fps; they move into config when the Phase 2 FSM replaces this port.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from footvision import vendor
from footvision.pipeline.dag import StageContext
from footvision.schemas import RallyState
from footvision.stages.ball import read_ball_parquet
from footvision.stages.base import BaseStage, write_json
from footvision.stages.probe import load_probe

# Upstream tuned values (beach-volley-vision pipeline.yaml @ 5cb306d), defined at 30 fps.
UPSTREAM_ACTIVATION_FRAMES_30FPS = 3
UPSTREAM_SUSTAIN_FRAMES_30FPS = 3
UPSTREAM_SUSTAIN_WINDOW_30FPS = 15
UPSTREAM_MIN_RALLY_S = 4.0
UPSTREAM_MIN_CONFIDENCE = 0.4


def detector_config(fps: float, dead_after_lost_s: float) -> Any:
    mod = vendor.rally_detector()
    k = fps / 30.0
    return mod.RallyDetectorConfig(
        activation_frames=max(1, round(UPSTREAM_ACTIVATION_FRAMES_30FPS * k)),
        dead_frames=max(1, round(dead_after_lost_s * fps)),
        min_rally_s=UPSTREAM_MIN_RALLY_S,
        pre_buffer_s=0.0,  # raw boundaries; clip padding is a rendering concern
        post_buffer_s=0.0,
        split_post_buffer_s=0.0,
        min_confidence=UPSTREAM_MIN_CONFIDENCE,
        sustain_frames=max(1, round(UPSTREAM_SUSTAIN_FRAMES_30FPS * k)),
        sustain_window=max(1, round(UPSTREAM_SUSTAIN_WINDOW_30FPS * k)),
        output_mode="split",  # never merge adjacent rallies
    )


def segment_rallies(
    frames: list[int],
    visible: list[bool],
    x: list[float],
    y: list[float],
    conf: list[float],
    fps: float,
    width: int,
    height: int,
    dead_after_lost_s: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    mod = vendor.rally_detector()
    det = mod.RallyDetector(
        detector_config(fps, dead_after_lost_s), fps=fps, frame_width=width, frame_height=height
    )
    for f, v, bx, by, c in zip(frames, visible, x, y, conf, strict=True):
        det.update(
            mod.FrameDetection(
                frame_idx=f,
                timestamp=f / fps,
                ball_detected=bool(v),
                ball_confidence=float(c) if v else 0.0,
                ball_x=float(bx) if v else None,
                ball_y=float(by) if v else None,
            )
        )
    segments = det.finalize()
    last = frames[-1] if frames else 0
    rallies = [
        {
            "rally_id": i,
            "start_frame": max(0, round(s.start * fps)),
            "end_frame": min(last, round(s.end * fps)),
            "start_s": round(s.start, 3),
            "end_s": round(s.end, 3),
        }
        for i, s in enumerate(segments, 1)
    ]
    diagnostics: dict[str, Any] = det.diagnostics()
    return rallies, diagnostics


class RallyStage(BaseStage):
    name = "rally"
    inputs = ("probe", "ball")
    config_sections = ("rally",)
    code_version = "1"

    def run(self, ctx: StageContext) -> Path:
        probe = load_probe(ctx.inputs["probe"])
        df = read_ball_parquet(ctx.inputs["ball"])
        rallies, diag = segment_rallies(
            df["frame"].tolist(),
            df["visible"].tolist(),
            df["x_px"].fillna(0.0).tolist(),
            df["y_px"].fillna(0.0).tolist(),
            df["conf"].fillna(0.0).tolist(),
            probe.fps,
            probe.width,
            probe.height,
            ctx.config.rally.dead_after_lost_s,
        )
        return write_json(
            ctx.out_dir / "rallies.json",
            {
                "fps": probe.fps,
                "states": [s.value for s in RallyState],
                "source": f"upstream RallyDetector @ {vendor.UPSTREAM_COMMIT[:7]} "
                "(SERVE_READY not implemented: Phase 2)",
                "rallies": rallies,
                "diagnostics": diag,
            },
        )
