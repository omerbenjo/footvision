"""Roboflow COCO export inspector."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from footvision.cli import app
from footvision.training.coco_inspect import inspect, original_stem, runs, source_and_frame

CATS = [{"id": 0, "name": "ball"}, {"id": 1, "name": "player"}]


def _split(root: Path, name: str, files: list[str], boxes: list[tuple[int, int, float]]) -> None:
    d = root / name
    d.mkdir(parents=True)
    data = {
        "categories": CATS,
        "images": [
            {"id": i, "file_name": f, "width": 1920, "height": 1080} for i, f in enumerate(files)
        ],
        "annotations": [
            {"id": k, "image_id": img, "category_id": cat, "bbox": [0, 0, size, size]}
            for k, (img, cat, size) in enumerate(boxes)
        ],
    }
    (d / "_annotations.coco.json").write_text(json.dumps(data))


@pytest.fixture
def export(tmp_path: Path) -> Path:
    # match1 frames 100..109 in train (one of them twice: an augmented copy), 110 in valid.
    train = [f"match1_{n}_jpg.rf.{n:08x}.jpg" for n in range(100, 110)]
    train.append("match1_105_jpg.rf.deadbeef.jpg")
    train.append("other-clip-3_png.rf.0a1b.jpg")
    boxes = [(i, 0, 12.0) for i in range(len(train) - 1)] + [(0, 1, 80.0)]
    _split(tmp_path, "train", train, boxes)
    _split(tmp_path, "valid", ["match1_110_jpg.rf.ff.jpg", "match1_105_jpg.rf.aa.jpg"], [])
    return tmp_path


def test_helpers() -> None:
    assert original_stem("match1_105_jpg.rf.deadbeef.jpg") == "match1_105"
    assert source_and_frame("other-clip-3") == ("other-clip", 3)
    assert source_and_frame("nonumber") == ("nonumber", None)
    assert runs([5, 1, 2, 3, 7, 6, 3]) == [3, 3]
    assert runs([]) == []


def test_inspect(export: Path) -> None:
    s = inspect(export, seq_len=8)
    assert s["splits"]["train"] == {"images": 12, "boxes": 12, "image_sizes": {"1920x1080": 12}}
    assert s["classes"]["ball"]["boxes"] == 11
    assert s["classes"]["ball"]["size_px"]["p50"] == 12.0
    assert s["classes"]["player"]["images"] == 1
    assert s["unlabeled_images"] == 1 + 2  # other-clip in train, both valid images
    assert s["unique_source_frames"] == 12  # match1 100..110 + other-clip-3
    assert s["augmented_copies"] == 2  # match1_105 twice more (train copy + valid)
    assert s["sources"] == 2
    assert s["frames_per_source"] == {"match1": 11, "other-clip": 1}
    assert s["sequences"] == {"longest_run": 11, "runs_ge_8": 1, "frames_in_runs_ge_8": 11}
    assert s["leakage_between_splits"] == {"train/valid": 1}


def test_missing_export(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        inspect(tmp_path)


def test_cli(export: Path, tmp_path: Path) -> None:
    out = tmp_path / "summary.json"
    res = CliRunner().invoke(
        app, ["train", "inspect-coco", "--dir", str(export), "--out", str(out)]
    )
    assert res.exit_code == 0, res.output
    assert json.loads(out.read_text())["sources"] == 2
