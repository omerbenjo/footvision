"""`eval/manifest.yaml`: the fixed test set. Test videos are NEVER used for training;
training code must call `assert_not_in_test_set` on every training video."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from footvision.evaluation.ball import VisibilityScheme

DEFAULT_MANIFEST = Path("eval/manifest.yaml")


class EvalEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    video: Path | None = None  # source video (to locate outputs/<video_id>/)
    height: int | None = Field(default=None, gt=0)  # override when the video isn't present
    ball: Path | None = None  # TrackNet CSV
    ball_visibility: VisibilityScheme = "tracknet"
    pred: Path | None = None  # explicit ball.parquet (otherwise from outputs/)
    run_dir: Path | None = None  # explicit outputs/<video_id>/ (otherwise from `video`)
    rallies: Path | None = None  # CSV rally_id,start_frame,end_frame
    touches: Path | None = None  # CSV frame,player,body_part,type
    players: Path | None = None  # CSV frame,player_id,x1,y1,x2,y2
    court_points: Path | None = None  # CSV frame,x_px,y_px,x_m,y_m


class EvalManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 1
    videos: list[EvalEntry] = Field(default_factory=list)


def load_manifest(path: Path) -> EvalManifest:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return EvalManifest.model_validate(data)


def resolve_relative(base: Path, p: Path) -> Path:
    return p if p.is_absolute() else (base / p)


class LeakedTestVideoError(RuntimeError):
    pass


def assert_not_in_test_set(video: Path, manifest: EvalManifest, base: Path) -> None:
    resolved = video.resolve()
    for e in manifest.videos:
        if e.video is not None and resolve_relative(base, e.video).resolve() == resolved:
            raise LeakedTestVideoError(
                f"{video} is in the eval test set ({e.id}); never train on it"
            )
