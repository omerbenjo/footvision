"""Phase 1 tooling: pre-annotation export, hard examples, test-set guard, dataset, fine-tune."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from footvision.config import PipelineConfig
from footvision.evaluation.manifest import EvalEntry, EvalManifest, LeakedTestVideoError
from footvision.training.dataset import TrainingSpec, TrainingVideo, build_dataset, dense_labels
from footvision.training.finetune import FinetuneArgs, check_dataset, command
from footvision.training.guard import check_training_video, source_sidecar
from footvision.training.hard_examples import extract, rank_windows
from footvision.training.preannotate import ball_to_tracknet
from footvision.video import video_ref
from footvision.weights import ManifestEntry, WeightsError, sha256_file, write_manifest

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _ball(n: int, missing: range = range(0)) -> pd.DataFrame:
    f = np.arange(n)
    vis = ~np.isin(f, list(missing))
    return pd.DataFrame({
        "frame": f, "visible": vis, "x_px": np.where(vis, 100.0 + f, np.nan),
        "y_px": np.where(vis, 50.0, np.nan), "conf": np.where(vis, 0.9, np.nan),
        "outlier": False, "interpolated": False,
    })  # fmt: skip


def _video(path: Path, n: int = 30, seed: int = 0) -> Path:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 25.0, (64, 48))
    rng = np.random.default_rng(seed)
    for _ in range(n):
        vw.write(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
    vw.release()
    return path


def test_ball_to_tracknet() -> None:
    ball = _ball(10, missing=range(3, 5))
    ball.loc[6, "interpolated"] = True
    df = ball_to_tracknet(ball, 2, 8)
    assert list(df["Frame"]) == [0, 1, 2, 3, 4, 5]
    assert list(df["Visibility"]) == [1, 0, 0, 1, 0, 1]  # interpolated -> annotator confirms
    assert df.iloc[0]["X"] == 102


def test_rank_windows_prefers_missing_ball(config: PipelineConfig) -> None:
    ball = _ball(400, missing=range(210, 260))
    cfg = config.training.model_copy(update={"hard_max_clips": 3})
    wins = rank_windows(ball, [(0, 399)], 50, cfg)
    assert wins and wins[0].start == 200 and wins[0].score >= 0.8
    assert all(a.stop <= b.start or a.start >= b.stop for a in wins for b in wins if a is not b)
    assert rank_windows(_ball(400), [(0, 399)], 50, cfg) == []  # nothing hard


def _manifest(test_video: Path) -> EvalManifest:
    return EvalManifest(videos=[EvalEntry(id="t", video=test_video)])


def test_guard_refuses_path_copy_and_clip(tmp_path: Path) -> None:
    test = _video(tmp_path / "test.mp4", seed=1)
    m = _manifest(test)
    with pytest.raises(LeakedTestVideoError):
        check_training_video(test, m, tmp_path)
    copy = tmp_path / "copy.mp4"
    shutil.copy(test, copy)
    with pytest.raises(LeakedTestVideoError, match="copy"):
        check_training_video(copy, m, tmp_path)
    clip = _video(tmp_path / "clip.mp4", seed=2)
    check_training_video(clip, m, tmp_path)  # fine on its own
    source_sidecar(clip).write_text(json.dumps({"fingerprint": video_ref(test).fingerprint}))
    with pytest.raises(LeakedTestVideoError, match="cut from"):
        check_training_video(clip, m, tmp_path)


@needs_ffmpeg
def test_hard_examples_and_dataset(config: PipelineConfig, tmp_path: Path) -> None:
    src = _video(tmp_path / "match.mp4", n=120, seed=3)
    cfg = config.training.model_copy(update={"hard_window_s": 1.0, "min_visible_frames": 5})
    summary = extract(video_ref(src), _ball(120, range(40, 55)), [(0, 119)], 25.0, cfg,
                      tmp_path / "hard")  # fmt: skip
    first = summary["clips"][0]
    clip = tmp_path / "hard" / "clips" / first["clip"]
    assert clip.is_file() and source_sidecar(clip).is_file()
    csv = tmp_path / "hard" / "clips" / first["csv"]
    spec = TrainingSpec(name="t", videos=[TrainingVideo(video=clip, ball=csv)])
    test = _video(tmp_path / "test.mp4", seed=9)
    meta = build_dataset(spec, tmp_path / "ds", _manifest(test), tmp_path, cfg)
    used = [v for v in meta["videos"] if "rally_id" in v]
    assert len(used) == 1 and used[0]["frames"] == 25
    root = tmp_path / "ds" / "train" / "t"
    assert len(list((root / "frame" / "1_01_00").glob("*.png"))) == 25
    labels = pd.read_csv(root / "csv" / "1_01_00_ball.csv")
    assert list(labels.columns) == ["Frame", "Visibility", "X", "Y"] and len(labels) == 25
    assert (root / "median.npz").is_file()
    assert check_dataset(tmp_path / "ds", _manifest(test), tmp_path) == 1
    # the source match is a test video -> the clip is refused
    with pytest.raises(LeakedTestVideoError):
        build_dataset(spec, tmp_path / "ds2", _manifest(src), tmp_path, cfg)


def test_dense_labels_fill_unlabeled() -> None:
    gt = pd.DataFrame({"frame": [0, 2], "visible": [True, False], "x": [5.4, 0], "y": [6.6, 0]})
    df, unlabeled = dense_labels(gt, 4)
    assert unlabeled == 2 and list(df["Visibility"]) == [1, 0, 0, 0]
    assert (df.iloc[0]["X"], df.iloc[0]["Y"]) == (5, 7)


def test_finetune_command_checks_weights(tmp_path: Path) -> None:
    w = tmp_path / "w" / "tracknet_best.pt"
    w.parent.mkdir()
    w.write_bytes(b"ckpt")
    args = FinetuneArgs(tmp_path / "ds", w, tmp_path / "runs", epochs=3)
    with pytest.raises(WeightsError):
        command(args)  # not in a manifest
    write_manifest({w.name: ManifestEntry(w.name, "test", "r", sha256_file(w), 4, "MIT", "now")},
                   w.parent)  # fmt: skip
    cmd = command(args)
    assert cmd[1].endswith("scripts/finetune_tracknet.py") and "--epochs" in cmd
    assert cmd[cmd.index("--epochs") + 1] == "3" and "--fast" not in cmd
