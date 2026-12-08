from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from footvision.config import PipelineConfig, load_pipeline_config


def _raw() -> dict:  # type: ignore[type-arg]
    return yaml.safe_load(Path("configs/pipeline.yaml").read_text())


def test_pipeline_yaml_has_spec_values(config: PipelineConfig) -> None:
    assert config.court.size_m == 8.5
    assert config.court.net_height_m == 2.2
    assert config.rules.max_touches_per_side == 3
    assert config.rules.no_consecutive_touch is True
    assert (config.video.min_fps, config.video.min_height) == (50, 1080)
    assert config.ball.heatmap_threshold == 0.5
    assert config.ball.max_residual_px == 25
    assert config.ball.max_gap_frames == 8
    assert config.players.det_conf == 0.4
    assert config.players.court_margin_m == 2.0
    assert config.players.reid_max_gap_s == 2.0
    assert config.players.reid_max_dist_m == 1.5
    assert config.players.max_speed_mps == 10
    assert (config.rally.serve_still_s, config.rally.serve_timeout_s) == (0.5, 15)
    assert config.rally.dead_after_lost_s == 2.0
    t = config.touches
    assert (t.k_frames, t.min_turn_deg, t.speed_ratio_range) == (3, 35, (0.6, 1.6))
    assert (t.max_dist_bbox_ratio, t.nms_window, t.attribution_window) == (0.25, 6, 6)


@pytest.mark.parametrize("size", [7.9, 9.1, 18])
def test_court_size_must_be_8_to_9(size: float) -> None:
    raw = _raw()
    raw["court"]["size_m"] = size
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(raw)


def test_max_touches_at_least_one() -> None:
    raw = _raw()
    raw["rules"]["max_touches_per_side"] = 0
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(raw)


def test_speed_ratio_range_ordered() -> None:
    raw = _raw()
    raw["touches"]["speed_ratio_range"] = [1.6, 0.6]
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(raw)


def test_unknown_keys_rejected() -> None:
    raw = _raw()
    raw["ball"]["typo_threshold"] = 1
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(raw)


def test_court_config_overrides(tmp_path: Path) -> None:
    court = tmp_path / "c.yaml"
    court.write_text("name: t\ncourt: {size_m: 9, net_height_m: 2.2}\n")
    cfg = load_pipeline_config(court_config=court)
    assert cfg.court.size_m == 9
    assert cfg.rules.max_touches_per_side == 3


def test_example_court_config_loads() -> None:
    assert (
        load_pipeline_config(court_config=Path("configs/court/frishman.yaml")).court.size_m == 8.5
    )
