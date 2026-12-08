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
