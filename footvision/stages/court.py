"""`court` stage: turn the user's court clicks into `calibration.json` (H, camera, net check).

The clicks are a manual input stored at `outputs/<video_id>/manual/court_clicks.json`.
They come from the OpenCV click tool (`footvision court calibrate`, or automatically when
`footvision run` is interactive) or from explicit coordinates. Their content is part of the
stage's cache key, so re-clicking invalidates `court` and everything downstream.
"""

from __future__ import annotations

import logging
from pathlib import Path

from footvision.court import CourtClicks, calibrate
from footvision.pipeline.dag import StageContext
from footvision.stages.base import BaseStage, read_json, write_json
from footvision.stages.probe import load_probe

log = logging.getLogger(__name__)


class CourtClicksMissingError(RuntimeError):
    pass


def clicks_path(run_dir: Path) -> Path:
    return run_dir / "manual" / "court_clicks.json"


def save_clicks(run_dir: Path, clicks: CourtClicks) -> Path:
    return write_json(clicks_path(run_dir), clicks.model_dump(mode="json"))


def load_clicks(run_dir: Path) -> CourtClicks | None:
    path = clicks_path(run_dir)
    return CourtClicks.model_validate(read_json(path)) if path.is_file() else None


class CourtStage(BaseStage):
    name = "court"
    inputs = ("probe",)
    config_sections = ("court",)
    code_version = "1"

    def external_inputs(self, ctx: StageContext) -> list[Path]:
        return [clicks_path(ctx.run_dir)]

    def run(self, ctx: StageContext) -> Path:
        clicks = load_clicks(ctx.run_dir)
        if clicks is None:
            if not ctx.options.get("interactive", False):
                raise CourtClicksMissingError(
                    f"no court clicks for {ctx.video.video_id}. Run "
                    f"`footvision court calibrate --video {ctx.video.path}` first, "
                    "or re-run `footvision run` with --interactive."
                )
            from footvision.court_tool import collect_clicks

            probe = load_probe(ctx.inputs["probe"])
            clicks = collect_clicks(
                ctx.video.path,
                size_m=ctx.config.court.size_m,
                net_height_m=ctx.config.court.net_height_m,
                fps=probe.fps,
            )
            if clicks is None:
                raise CourtClicksMissingError("court calibration aborted by the user")
            save_clicks(ctx.run_dir, clicks)

        if clicks.size_m != ctx.config.court.size_m:
            log.warning(
                "court size chosen at calibration (%g m) differs from config (%g m); "
                "using the calibration value",
                clicks.size_m,
                ctx.config.court.size_m,
            )
        cal = calibrate(clicks, ctx.config.court.net_height_m)
        if not cal.net_check.ok:
            log.warning(
                "net check failed: max error %.0f cm > %.0f cm (%s). Re-click the court.",
                cal.net_check.max_error_m * 100,
                cal.net_check.threshold_m * 100,
                cal.net_check.method,
            )
        return write_json(ctx.out_dir / "calibration.json", cal.model_dump(mode="json"))
