from __future__ import annotations

import json
from pathlib import Path

from footvision.config import PipelineConfig
from footvision.pipeline.version import pipeline_version


def test_pipeline_version_tracks_config_and_weights(config: PipelineConfig, tmp_path: Path) -> None:
    base = pipeline_version(config, tmp_path)
    assert base == pipeline_version(config, tmp_path)
    changed = config.model_copy(
        update={"ball": config.ball.model_copy(update={"max_gap_frames": 9})}
    )
    assert pipeline_version(changed, tmp_path) != base
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "file": "w.pt",
                        "source": "s",
                        "revision": "r",
                        "sha256": "ab",
                        "size_bytes": 1,
                        "license": "MIT",
                        "downloaded_at": "t",
                    }
                ]
            }
        )
    )
    assert pipeline_version(config, tmp_path) != base
