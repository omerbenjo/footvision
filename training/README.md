# training/ (Phase 1)

TrackNet fine-tune on footvolley, starting from the upstream checkpoint
(`weights/tracknet_best.pt`). Planned contents: data conversion (TrackNet CSV → frames/NPZ),
training entry point and notebooks; GPU runs on hourly cloud GPUs or Colab.

Rules:
* Whole videos go to train or test, never single frames (no leakage between adjacent frames).
* Every training video must pass
  `footvision.evaluation.manifest.assert_not_in_test_set()`; the eval test set is never trained on.
* Outputs: `weights/tracknet_footvolley_v<N>.pt` + a manifest entry; `runs/` is gitignored.
