from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from footvision.config import PipelineConfig
from footvision.stages.probe import ffprobe, parse_probe


def _data(w: int, h: int, rate: str, rotation: int | None = None) -> dict:  # type: ignore[type-arg]
    stream: dict = {  # type: ignore[type-arg]
        "width": w,
        "height": h,
        "avg_frame_rate": rate,
        "r_frame_rate": rate,
        "nb_frames": "600",
        "duration": "10.0",
        "codec_name": "h264",
        "pix_fmt": "yuv420p",
    }
    if rotation is not None:
        stream["side_data_list"] = [{"rotation": rotation}]
    return {"streams": [stream], "format": {"duration": "10.0"}}


def test_good_video_not_flagged(config: PipelineConfig) -> None:
    r = parse_probe(_data(1920, 1080, "60000/1001"), Path("v.mp4"), config.video)
    assert r.fps == pytest.approx(59.94, abs=0.01)
    assert not r.low_reliability and r.n_frames == 600


def test_low_fps_and_resolution_flagged(config: PipelineConfig) -> None:
    r = parse_probe(_data(1280, 720, "30/1"), Path("v.mp4"), config.video)
    assert r.low_reliability
    assert len(r.reasons) == 2


def test_rotation_swaps_dimensions(config: PipelineConfig) -> None:
    r = parse_probe(_data(1920, 1080, "60/1", rotation=-90), Path("v.mp4"), config.video)
    assert (r.width, r.height, r.rotation) == (1080, 1920, 270)
    assert not r.low_reliability  # short side is 1080


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_ffprobe_real_file(tmp_path: Path, config: PipelineConfig) -> None:
    out = tmp_path / "t.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=25",
            "-t",
            "1",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        check=True,
    )
    r = parse_probe(ffprobe(out), out, config.video)
    assert (r.width, r.height, r.fps) == (320, 240, 25.0)
    assert r.n_frames == 25 and r.low_reliability
