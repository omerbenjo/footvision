"""Court keypoint training set: un-stretching, renaming, dropping and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from footvision.cli import app
from footvision.training.court_keypoints import FLIP_INDEX, KEYPOINTS, build_court_set

NAMES = [
    "top-left-cornet",
    "top-post",
    "top-right-corner",
    "bot-right-corner",
    "bot-post",
    "bot-left-corner",
]


def _export(root: Path) -> None:
    for split in ("train", "valid", "test"):
        d = root / split
        d.mkdir(parents=True)
        images, anns = [], []
        for i in range(3):
            name = f"v_{split}_f{i}.jpg"
            cv2.imwrite(str(d / name), np.full((64, 64, 3), 100, np.uint8))
            images.append({"id": i, "file_name": name, "width": 64, "height": 64})
        # image 0: far-left (32, 16) and near-post (16, 48); image 1: nothing labelled;
        # image 2: no annotation at all.
        kp0 = [32, 16, 2] + [0, 0, 0] * 3 + [16, 48, 2] + [0, 0, 0]
        anns.append(
            {
                "id": 1,
                "image_id": 0,
                "category_id": 1,
                "bbox": [0, 8, 64, 48],
                "keypoints": kp0,
                "num_keypoints": 2,
            }
        )
        anns.append(
            {
                "id": 2,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 64, 64],
                "keypoints": [0, 0, 0] * 6,
                "num_keypoints": 0,
            }
        )
        coco = {
            "images": images,
            "annotations": anns,
            "categories": [
                {"id": 0, "name": "court-keypoints"},
                {"id": 1, "name": "court-keypoints", "keypoints": NAMES},
            ],
        }
        (d / "_annotations.coco.json").write_text(json.dumps(coco))


def test_build_unstretches_and_drops(tmp_path: Path) -> None:
    _export(tmp_path / "src")
    summary = build_court_set(tmp_path / "src", tmp_path / "out", size=(128, 72))
    assert summary["train"] == {
        "images": 1,
        "dropped": 2,
        "sources": 1,
        "visible": {k: int(k in ("far_left_corner", "near_post")) for k in KEYPOINTS},
    }
    data = json.loads((tmp_path / "out/test/annotations.json").read_text())
    assert data["keypoints"] == list(KEYPOINTS)
    (item,) = data["items"]
    assert item["keypoints"][0] == [64.0, 18.0, 2]  # x*2, y*72/64
    assert item["keypoints"][4] == [32.0, 54.0, 2]
    assert item["box"] == [0.0, 9.0, 128.0, 63.0]
    assert cv2.imread(str(tmp_path / "out/test" / item["file"])).shape == (72, 128, 3)


def test_flip_swaps_left_and_right() -> None:
    flipped = [KEYPOINTS[i] for i in FLIP_INDEX]
    assert flipped[0] == "far_right_corner" and flipped[1] == "far_post"
    assert flipped[3] == "near_left_corner" and flipped[4] == "near_post"


def test_cli_court_set_zips(tmp_path: Path) -> None:
    _export(tmp_path / "src")
    res = CliRunner().invoke(
        app,
        [
            "train",
            "court-set",
            "--dir",
            str(tmp_path / "src"),
            "--out",
            str(tmp_path / "court"),
            "--zip",
            str(tmp_path / "court.zip"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / "court.zip").is_file()
