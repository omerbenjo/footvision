# eval/

* `manifest.yaml` — the fixed test set (never used for training).
* `annotations/` — committed ground truth for test videos (small CSV/JSON files only).
* `results/` — `<pipeline_version>.json` written by `footvision eval ...` (gitignored).

Metrics and MVP targets (spec): ball F1 ≥ 0.85 (10 px @1080p); rally boundary IoU ≥ 0.85;
touch F1 ≥ 0.80 (±3 frames); attribution accuracy ≥ 0.85; body part accuracy ≥ 0.75;
ID switches per rally ≤ 0.2; court mapping error ≤ 30 cm; processing ≤ 1.5 GPU-min per match-min.
