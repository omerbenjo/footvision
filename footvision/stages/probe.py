"""`probe` stage: read fps, resolution and duration with ffprobe.

Videos below `video.min_fps` or `video.min_height` are processed anyway but flagged
`low_reliability` (spec: warn, don't reject).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from footvision.config import VideoConfig
from footvision.pipeline.dag import StageContext
from footvision.stages.base import BaseStage, read_json, write_json

log = logging.getLogger(__name__)


class ProbeResult(BaseModel):
    path: str
    width: int  # display orientation (rotation applied)
    height: int
    rotation: int
    fps: float
    avg_frame_rate: str
    r_frame_rate: str
    n_frames: int
    duration_s: float
    codec: str
    pix_fmt: str | None
    low_reliability: bool
    reasons: list[str]


class ProbeError(RuntimeError):
    pass


def _rate(text: str | None) -> float:
    if not text or text in {"0/0", "0"}:
        return 0.0
    try:
        return float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _rotation(stream: dict[str, Any]) -> int:
    for side in stream.get("side_data_list", []) or []:
        if "rotation" in side:
            return round(float(side["rotation"])) % 360
    rotate = (stream.get("tags") or {}).get("rotate")
    return int(rotate) % 360 if rotate is not None else 0


def ffprobe(path: Path) -> dict[str, Any]:
    exe = shutil.which("ffprobe")
    if exe is None:
        raise ProbeError("ffprobe not found on PATH (install ffmpeg)")
    proc = subprocess.run(
        [
            exe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "-select_streams",
            "v:0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ProbeError(f"ffprobe failed on {path}: {proc.stderr.strip()}")
    data: dict[str, Any] = json.loads(proc.stdout)
    return data


def parse_probe(data: dict[str, Any], path: Path, video_cfg: VideoConfig) -> ProbeResult:
    streams = data.get("streams") or []
    if not streams:
        raise ProbeError(f"no video stream in {path}")
    s = streams[0]
    fmt = data.get("format") or {}
    rotation = _rotation(s)
    w, h = int(s["width"]), int(s["height"])
    if rotation in (90, 270):
        w, h = h, w
    fps = _rate(s.get("avg_frame_rate")) or _rate(s.get("r_frame_rate"))
    duration = float(s.get("duration") or fmt.get("duration") or 0.0)
    n_frames = int(s.get("nb_frames") or 0) or round(duration * fps)

    reasons: list[str] = []
    if fps < video_cfg.min_fps:
        reasons.append(f"fps {fps:.2f} < {video_cfg.min_fps:g}")
    # Short side, so a portrait recording is judged by its real resolution.
    if min(w, h) < video_cfg.min_height:
        reasons.append(f"resolution {w}x{h} below {video_cfg.min_height}p")
    return ProbeResult(
        path=str(path),
        width=w,
        height=h,
        rotation=rotation,
        fps=fps,
        avg_frame_rate=str(s.get("avg_frame_rate")),
        r_frame_rate=str(s.get("r_frame_rate")),
        n_frames=n_frames,
        duration_s=duration,
        codec=str(s.get("codec_name")),
        pix_fmt=s.get("pix_fmt"),
        low_reliability=bool(reasons),
        reasons=reasons,
    )


def load_probe(path: Path) -> ProbeResult:
    return ProbeResult.model_validate(read_json(path))


class ProbeStage(BaseStage):
    name = "probe"
    inputs = ()
    config_sections = ("video",)
    code_version = "1"

    def run(self, ctx: StageContext) -> Path:
        result = parse_probe(ffprobe(ctx.video.path), ctx.video.path, ctx.config.video)
        if result.low_reliability:
            log.warning("low-reliability video (%s); processing anyway", "; ".join(result.reasons))
        return write_json(ctx.out_dir / "probe.json", result.model_dump())
