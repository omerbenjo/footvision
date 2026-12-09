# training/ (Phase 1)

TrackNet fine-tune on footvolley, starting from the upstream checkpoint
(`weights/tracknet_best.pt`).

```bash
# 1. run the pipeline on a training match (ball + rally stages)
uv run footvision run --video data/raw/m1.mp4 --stage rally
# 2. mine hard examples: clips/<id>_<start>.mp4 + pre-filled *_ball.csv + .source.json
uv run footvision train hard-examples --video data/raw/m1.mp4 --out-dir data/hard_examples/m1
#    (or export a whole track: footvision train export-ball --video ... --out m1_ball.csv)
# 3. correct the CSVs (CVAT / Label Studio / upstream annotate_ball.py)
# 4. list the corrected clips in training/sets/<name>.yaml (see footvision/training/dataset.py)
uv run footvision train dataset --spec training/sets/footvolley_v1.yaml
# 5. on the GPU machine
uv run footvision train finetune --epochs 30 --val-rallies 5 [--dry-run]
```

Rules:
* Whole videos go to train or test, never single frames (no leakage between adjacent frames).
* `train hard-examples`, `train dataset` and `train finetune` all run the test-set guard. It
  refuses any video in `eval/manifest.yaml`, matching on path and on content fingerprint (so
  copies are caught), and any clip whose `.source.json` names a test video.
* Outputs: `weights/tracknet_footvolley_v<N>.pt` plus a weights manifest entry. `runs/` and
  `data/` are gitignored.
* Each new checkpoint must beat the previous one on `footvision eval ball` before it replaces
  `ball.model` in `configs/pipeline.yaml`.

## Player-only detector on Colab

1. `uv run footvision train detector --dir data/roboflow/beach-volleyball-players-teams --dry-run`
   builds `data/training/players/`, which holds one `player` class.
2. Zip it with `cd data/training && zip -qr players_rfdetr.zip players`, then upload it to
   `MyDrive/footvision/`.
3. Open `training/colab/train_players_rfdetr.ipynb` in Colab (T4 GPU) and choose Run all.
4. Put the resulting `checkpoint_best_total.pth` at
   `weights/players_ft/rfdetr-medium-players.pth` (ADR-0030). Keep its attribution: the data
   is CC BY 4.0.

## Ball-only detector on Colab

1. `uv run footvision train detector --dir data/roboflow/footvolley-ball-detector-v3
   --class-name ball --work-dir data/training/ball --resolution 640 --dry-run` builds
   `data/training/ball/`. Train frames near-identical to a valid/test frame are left out
   (`--no-drop-twins` keeps them).
2. Zip it with `cd data/training && zip -qr ball_rfdetr.zip ball`, then upload it to
   `MyDrive/footvision/`.
3. Open `training/colab/train_ball_rfdetr.ipynb` in Colab (T4 GPU) and choose Run all.
4. Score the checkpoint with `uv run footvision eval coco-ball --dir
   data/roboflow/footvolley-ball-detector-v3 --splits test --weights <checkpoint>`.

## Court keypoint model on Colab

1. `uv run footvision train court-set` builds `data/training/court/` (frames back at 16:9,
   960x540) and `data/training/court_keypoints.zip`. Upload the zip to `MyDrive/footvision/`.
2. Open `training/colab/train_court_keypoints.ipynb` in Colab (T4 GPU) and choose Run all.
   It resumes from `MyDrive/footvision/court_kp/last.pt` if the session drops.
3. Download `court_kp_best.pt`, `metrics.csv` and `test_metrics.json` (ADR-0033).
