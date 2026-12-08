"""Pipeline and court configuration, loaded from YAML into validated Pydantic models.

`configs/pipeline.yaml` holds every algorithm threshold (spec: all thresholds live in one
config, not in code). A court config (e.g. `configs/court/frishman.yaml`) overrides the
`court` and `rules` sections for a specific venue.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from footvision.paths import project_root


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CourtConfig(_Section):
    # Side length of each square half of the court (m). Full court is size_m x 2*size_m.
    size_m: float = Field(ge=8.0, le=9.0)
    net_height_m: float = Field(gt=0.0, le=3.0)


class RulesConfig(_Section):
    max_touches_per_side: int = Field(ge=1)
    no_consecutive_touch: bool


class VideoConfig(_Section):
    min_fps: float = Field(gt=0)
    min_height: int = Field(gt=0)


class BallConfig(_Section):
    model: Path
    heatmap_threshold: float = Field(gt=0.0, lt=1.0)
    max_residual_px: float = Field(gt=0.0)
    max_gap_frames: int = Field(ge=0)


class PlayersConfig(_Section):
    det_conf: float = Field(gt=0.0, le=1.0)
    court_margin_m: float = Field(ge=0.0)
    reid_max_gap_s: float = Field(gt=0.0)
    reid_max_dist_m: float = Field(gt=0.0)
    max_speed_mps: float = Field(gt=0.0)


class RallyConfig(_Section):
    serve_still_s: float = Field(gt=0.0)
    serve_timeout_s: float = Field(gt=0.0)
    dead_after_lost_s: float = Field(gt=0.0)


class TouchesConfig(_Section):
    k_frames: int = Field(ge=1)
    min_turn_deg: float = Field(gt=0.0, lt=180.0)
    speed_ratio_range: tuple[float, float]
    max_dist_bbox_ratio: float = Field(gt=0.0)
    nms_window: int = Field(ge=1)
    attribution_window: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_ratio_range(self) -> TouchesConfig:
        lo, hi = self.speed_ratio_range
        if not 0.0 < lo < hi:
            raise ValueError(f"speed_ratio_range must satisfy 0 < lo < hi, got {lo}, {hi}")
        return self


class PipelineConfig(_Section):
    court: CourtConfig
    rules: RulesConfig
    video: VideoConfig
    ball: BallConfig
    players: PlayersConfig
    rally: RallyConfig
    touches: TouchesConfig

    def section(self, name: str) -> dict[str, Any]:
        """JSON-serialisable dict of one section (used for cache keys)."""
        value = getattr(self, name)
        if not isinstance(value, BaseModel):
            raise KeyError(f"unknown config section: {name}")
        dumped: dict[str, Any] = value.model_dump(mode="json")
        return dumped

    def canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


class CourtFile(_Section):
    """A venue config: overrides `court` and `rules` of the pipeline config."""

    name: str
    location: str = ""
    court: CourtConfig
    rules: RulesConfig | None = None


DEFAULT_PIPELINE_CONFIG = Path("configs/pipeline.yaml")


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return data


def resolve(path: Path) -> Path:
    """Resolve a repo-relative path against the project root."""
    return path if path.is_absolute() else project_root() / path


def load_court_file(path: Path) -> CourtFile:
    return CourtFile.model_validate(_read_yaml(resolve(path)))


def load_pipeline_config(
    path: Path | None = None, court_config: Path | None = None
) -> PipelineConfig:
    """Load `configs/pipeline.yaml` (or `path`), optionally overridden by a court config."""
    raw = _read_yaml(resolve(path or DEFAULT_PIPELINE_CONFIG))
    if court_config is not None:
        court = load_court_file(court_config)
        raw["court"] = court.court.model_dump(mode="json")
        if court.rules is not None:
            raw["rules"] = court.rules.model_dump(mode="json")
    return PipelineConfig.model_validate(raw)
