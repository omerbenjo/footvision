from __future__ import annotations

from pathlib import Path

import pytest

from footvision.config import PipelineConfig, load_pipeline_config
from footvision.paths import project_root

ROOT = project_root()
WEIGHTS = ROOT / "weights" / "tracknet_best.pt"
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture
def config() -> PipelineConfig:
    return load_pipeline_config()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if WEIGHTS.is_file():
        return
    skip = pytest.mark.skip(reason="weights not downloaded (footvision weights pull)")
    for item in items:
        if "weights" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES
