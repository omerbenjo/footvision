"""Third-party COCO exports: inspector (copies, twins, sequences) and the ball baseline."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from typer.testing import CliRunner

from footvision.cli import app
from footvision.config import TrainingConfig
from footvision.evaluation.coco_ball import FrameResult, count, detect_frames, summarise
from footvision.evaluation.coco_players import PlayerFrame, iou_matrix, matched, recall
from footvision.training.coco_inspect import (
    inspect,
    load_export,
    original_stem,
    runs,
    source_and_frame,
)

SIZE = 192
BALL = 6
CATS = [{"id": 0, "name": "footvolley-ball", "supercategory": "none"}]


def _base(seed: int) -> NDArray[np.uint8]:
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 230, (SIZE // 8, SIZE // 8), dtype=np.uint8)
    smooth = cv2.resize(noise, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    return np.minimum(smooth, 200).astype(np.uint8)  # below the ball's 255


def _frame(seed: int, ball: tuple[int, int] | None, gain: float = 1.0) -> NDArray[np.uint8]:
    img = _base(seed).astype(np.float64)
    if ball is not None:
        x, y = ball
        img[y : y + BALL, x : x + BALL] = 255
    out = np.clip(img * gain, 0, 255).astype(np.uint8)
    return np.asarray(cv2.cvtColor(out, cv2.COLOR_GRAY2BGR), dtype=np.uint8)


def _write(root: Path, split: str, items: list[tuple[str, NDArray[np.uint8], list[float]]]) -> None:
    d = root / split
    d.mkdir(parents=True)
    images, anns = [], []
    for i, (name, img, box) in enumerate(items):
        cv2.imwrite(str(d / name), img, [cv2.IMWRITE_JPEG_QUALITY, 98])
        images.append({"id": i, "file_name": name, "width": SIZE, "height": SIZE})
        if box:
            anns.append({"id": len(anns), "image_id": i, "category_id": 0, "bbox": box})
    data = {"categories": CATS, "images": images, "annotations": anns}
    (d / "_annotations.coco.json").write_text(json.dumps(data))


def _ball_xy(n: int) -> tuple[int, int]:
    return 8 + 7 * n, 40


@pytest.fixture
def export(tmp_path: Path) -> Path:
    train = []
    for n in range(1, 11):  # one shot, frames 1..10, the ball moves 7 px per frame
        x, y = _ball_xy(n)
        train.append((f"frame{n:04d}_png.rf.{n:04x}.jpg", _frame(1, (x, y)), [x, y, BALL, BALL]))
    x, y = _ball_xy(5)
    for k, gain in enumerate((1.12, 0.9)):  # augmented copies, boxes off by rounding
        img = _frame(1, (x, y), gain)
        train.append((f"frame0005_png.rf.c0{k}.jpg", img, [x + 1, y, BALL - 0.6, BALL]))
    x, y = _ball_xy(7)  # a horizontally flipped copy
    flip = np.ascontiguousarray(_frame(1, (x, y))[:, ::-1])
    train.append(("frame0007_png.rf.f7.jpg", flip, [SIZE - x - BALL, y, BALL, BALL]))
    # another video exported with the same names
    train.append(("frame0001_png.rf.b1.jpg", _frame(2, (50, 50)), [50, 50, BALL, BALL]))
    _write(tmp_path, "train", train)
    x, y = _ball_xy(3)  # the same moment as train frame 3 under another name: a twin
    _write(tmp_path, "valid", [("dup_7_jpg.rf.d7.jpg", _frame(1, (x, y)), [x, y, BALL, BALL])])
    _write(tmp_path, "test", [("00042_png.rf.42.jpg", _frame(3, None), [])])
    return tmp_path


def test_helpers() -> None:
    assert original_stem("match1_105_jpg.rf.deadbeef.jpg") == "match1_105"
    assert source_and_frame("other-clip-3") == ("other-clip", 3)
    assert source_and_frame("00042") == ("", 42)
    assert source_and_frame("nonumber") == ("nonumber", None)
    assert runs([5, 1, 2, 3, 7, 6, 3]) == [3, 3]
    assert runs([]) == []


def test_inspect(export: Path) -> None:
    s = inspect(export, TrainingConfig(), seq_len=8)
    assert s["images"] == 16
    assert s["originals"] == 13
    assert s["augmented_copies"] == 3
    assert s["copies_per_original"] == {1: 11, 2: 1, 3: 1}
    assert s["stems_shared_by_several_originals"] == 1  # frame0001: two videos
    assert s["splits"]["train"]["originals"] == 11
    assert s["splits"]["test"]["originals_without_boxes"] == 1
    ball = s["classes"]["footvolley-ball"]
    assert ball["boxes"] == ball["originals"] == 12
    assert ball["size_px"]["p50"] == BALL
    assert s["sequences"] == {"longest_run": 10, "runs_ge_8": 1, "frames_in_runs_ge_8": 10}
    assert s["held_out_with_train_twin"] == {"valid": 1}
    assert s["originals_in_several_splits"] == 0
    assert "keypoints" not in s


def test_keypoint_summary(tmp_path: Path) -> None:
    d = tmp_path / "train"
    d.mkdir()
    cats = [{"id": 0, "name": "court"}, {"id": 1, "name": "court", "keypoints": ["a", "b", "c"]}]
    images, anns = [], []
    for i, flags in enumerate([(2, 2, 0), (2, 1, 0), (0, 2, 2)]):
        name = f"video_01_f{i:04d}_jpg.rf.{i}.jpg"
        cv2.imwrite(str(d / name), _frame(10 + i, None))
        images.append({"id": i, "file_name": name, "width": SIZE, "height": SIZE})
        kps = [v for f in flags for v in (10.0, 10.0, f)]
        anns.append({"id": i, "image_id": i, "category_id": 1, "bbox": [0, 0, 50, 50],
                     "keypoints": kps})  # fmt: skip
    data = {"categories": cats, "images": images, "annotations": anns}
    (d / "_annotations.coco.json").write_text(json.dumps(data))
    s = inspect(tmp_path, TrainingConfig())
    assert s["keypoints"] == {
        "per_keypoint": {
            "a": {"visible": 2, "occluded": 0},
            "b": {"visible": 2, "occluded": 1},
            "c": {"visible": 1, "occluded": 0},
        },
        "labelled_points_per_instance": {2: 3},
    }


def test_missing_export(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_export(tmp_path)


def test_cli_inspect(export: Path, tmp_path: Path) -> None:
    out = tmp_path / "summary.json"
    args = ["train", "inspect-coco", "--dir", str(export), "--out", str(out)]
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 0, res.output
    assert json.loads(out.read_text())["originals"] == 13


def _bright_spot(frames: Sequence[NDArray[np.uint8]]) -> list[tuple[NDArray[np.float64], ...]]:
    """Fake detector: the saturated square, if any, with confidence 0.9."""
    out = []
    for f in frames:
        ys, xs = np.nonzero(f[:, :, 0] >= 250)
        if len(xs):
            box = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=np.float64)
            out.append((box, np.array([0.9])))
        else:
            out.append((np.zeros((0, 4)), np.zeros(0)))
    return out


def test_detect_frames_maps_to_reference(export: Path) -> None:
    images = [im for im in load_export(export) if im.split != "train"]
    results = detect_frames(images, _bright_spot, aspect=16 / 9, batch=1)
    by_split = {r.split: r for r in results}
    valid = by_split["valid"]
    assert valid.pred is not None and len(valid.gt) == 1
    gx, gy, gw, gh = valid.gt[0]
    assert gw == pytest.approx(BALL * 1920 / SIZE) and gh == pytest.approx(BALL * 1080 / SIZE)
    # un-stretching and resizing move the centre by well under the 10 px tolerance
    assert np.hypot(valid.pred[0] - gx - gw / 2, valid.pred[1] - gy - gh / 2) < 10
    assert by_split["test"].gt == () and by_split["test"].pred is None
    assert count(results, 0.5, 10.0).tp == 1 and count(results, 0.5, 10.0).tn == 1


def test_count_and_summarise() -> None:
    box = (100.0, 100.0, 40.0, 40.0)  # centre 120, 120
    rs = [
        FrameResult("test", "a", (box,), (121.0, 119.0, 0.8)),  # TP
        FrameResult("test", "b", (box,), (135.0, 120.0, 0.8)),  # FP1 at 10 px, in the box
        FrameResult("test", "c", (box,), (121.0, 119.0, 0.2)),  # FN above 0.2
        FrameResult("test", "d", (), (500.0, 500.0, 0.7)),  # FP2
        FrameResult("valid", "e", (), None),  # TN
    ]
    c = count(rs, 0.5, 10.0)
    assert (c.tp, c.fp1, c.fp2, c.fn, c.tn) == (1, 1, 1, 1, 1)
    loose = count(rs, 0.5, None)
    assert (loose.tp, loose.fp1) == (2, 0)
    s = summarise(rs, thresholds=(0.1, 0.5))
    assert set(s) == {"all", "test", "valid"}
    assert s["all"]["frames"] == 5 and s["all"]["with_ball"] == 3  # type: ignore[index]


def test_player_recall() -> None:
    gt = ((100.0, 100.0, 50.0, 100.0), (400.0, 100.0, 20.0, 40.0))
    xyxy = np.array([[102.0, 98.0, 151.0, 203.0], [700.0, 700.0, 750.0, 800.0]])
    frame = PlayerFrame("test", "a", gt, ("player_b", "player_a"), xyxy, np.array([0.9, 0.5]))
    assert matched(gt, xyxy, 0.5) == [True, False]
    r = recall([frame], 0.4)
    assert r["recall"] == 0.5
    assert r["per_class"] == {
        "player_a": {"boxes": 1, "found": 0, "recall": 0.0},
        "player_b": {"boxes": 1, "found": 1, "recall": 1.0},
    }
    assert r["extra_detections_per_frame"] == 1.0
    assert recall([frame], 0.6)["extra_detections_per_frame"] == 0.0
    assert iou_matrix((), xyxy).shape == (0, 2)


def test_model_class_id_fine_tuned() -> None:
    from footvision.players.detect import model_class_id

    assert model_class_id(["player"], "player") == 0
    assert model_class_id(["ball", "player"], "player") == 1
    with pytest.raises(ValueError, match="not in checkpoint classes"):
        model_class_id(["player"], "person")


def test_merge_classes(export: Path, tmp_path: Path) -> None:
    from footvision.training.detector import DetectorTraining, merge_classes

    dst = tmp_path / "merged"
    summary = merge_classes(export, dst, "ball", limit=5)
    assert summary == {
        "train": {"images": 5, "boxes": 5},
        "valid": {"images": 1, "boxes": 1},
        "test": {"images": 1, "boxes": 0},
    }
    data = json.loads((dst / "train" / "_annotations.coco.json").read_text())
    assert [c["name"] for c in data["categories"]] == ["balls", "ball"]
    assert {a["category_id"] for a in data["annotations"]} == {1}
    first = dst / "train" / data["images"][0]["file_name"]
    assert first.is_symlink() and first.resolve().is_file()
    assert merge_classes(export, tmp_path / "none", "x", keep={"other"})["train"]["boxes"] == 0
    with pytest.raises(FileNotFoundError):
        merge_classes(tmp_path / "missing", tmp_path / "out", "x")
    spec = DetectorTraining("nano", Path("w.pth"), dst, tmp_path / "run", device="mps")
    kw = spec.train_kwargs()
    assert kw["dataset_dir"] == str(dst) and kw["device"] == "mps" and kw["tensorboard"] is False
    assert "device" not in DetectorTraining("nano", Path("w.pth"), dst, dst).train_kwargs()
    assert "resolution" not in DetectorTraining("nano", Path("w.pth"), dst, dst).model_kwargs()
    hi_res = DetectorTraining("nano", Path("w.pth"), dst, dst, resolution=640)
    assert hi_res.model_kwargs()["resolution"] == 640


def test_twin_exclusions(export: Path, tmp_path: Path) -> None:
    from footvision.training.detector import merge_classes, twin_exclusions

    drop = twin_exclusions(export, TrainingConfig())
    assert drop and {split for split, _ in drop} == {"train"}
    full = merge_classes(export, tmp_path / "full", "ball")
    kept = merge_classes(export, tmp_path / "kept", "ball", exclude=drop)
    assert kept["train"]["images"] == full["train"]["images"] - len(drop)
    assert kept["valid"] == full["valid"] and kept["test"] == full["test"]
