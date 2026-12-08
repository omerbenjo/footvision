# Decision log (ADR-lite)

Every decision and every deviation from [`SPEC.md`](SPEC.md) / [`SPEC.pdf`](SPEC.pdf) goes here.
Format: context → decision → consequences. Newest last.

---

## ADR-0001 — Phase 0 run autonomously
**Context.** The kickoff asks to wait for approval before building, before each commit and
before creating the GitHub repo. When starting the session the owner instructed: follow the
kickoff but don't ask for approval, run every command automatically.
**Decision.** Phase 0 was executed end to end without stopping. Commits, the private repo
`footvision`, the push of `phase-0-setup` and the PR were made without per-step approval.
The checks (`ruff check`, `ruff format --check`, `mypy footvision`, `pytest`) were still run
on the exact staged tree before every commit, and their full output is in the session report.
**Blocked in-session:** the `gh` token lacks the `workflow` scope, so GitHub refuses any push
containing `.github/workflows/ci.yml`. The `ci:` commit stays local until
`gh auth refresh -s workflow` is run. Docker Desktop was manually paused and the CLI cannot
resume it, so `docker compose up` / a live `GET /health` against real services is pending.
**Consequences.** Review the PR as the approval gate. The standing rule in `CLAUDE.md` (ask
before commit/push) applies again to future sessions.

## ADR-0002 — Upstream reuse: MIT → pinned git submodule, never edited
**Context.** `ddecks/beach-volley-vision` is MIT (© 2026 Devin Decker). Its `TrackNetV3/` is
the MIT original (© 2024 qaz812345). The HF weights `deadfast/beach-volley-vision-models`
are MIT.
**Decision.** `vendor/beach_volley_vision` is a submodule pinned at
`5cb306d14e56d6a8a2af2e509b02ee204b3830f9`. It is never edited. Upstream uses bare imports
(`from model import TrackNet`, `from events.rally_detector import ...`) that need its folders on
`sys.path`, so `footvision/vendor.py` loads the few self-contained files we reuse by path
under private names (`_bvv_*`) instead of polluting `sys.path` with generic names such as
`model` and `pipeline`.
Reused unchanged: `TrackNetV3/model.py` (network), `pipeline/inference.py::compute_median_bg`,
`pipeline/postprocess.py::BallTracker` (gravity Kalman), and
`pipeline/events/rally_detector.py` (rally FSM).
**Consequences.** Upstream updates = bump the submodule commit and `vendor.UPSTREAM_COMMIT`.
Wrappers in `footvision/stages/` own every adaptation.

## ADR-0003 — Player detector is RF-DETR + ByteTrack (not YOLO+SORT)
**Context.** Upstream README contradicts itself (status: RF-DETR; diagram: YOLO+SORT).
**Finding.** The code uses RF-DETR (`pipeline/detection/player_detector.py`, `rfdetr`,
COCO person class) and supervision's `ByteTrack` (`pipeline/tracking/botsort_tracker.py`, which
despite its name wraps `sv.ByteTrack`) plus a simple IoU tracker. Ultralytics appears only in
comments/docs. The diagram is stale.
**Decision.** Same stack as the spec: RF-DETR (Apache-2.0) as the optional `[players]` extra,
ByteTrack from supervision (MIT, core dependency). **No Ultralytics** (AGPL-3.0).

## ADR-0004 — Python 3.11 although upstream declares ≥ 3.12
**Decision.** Kept 3.11 as the kickoff requires (`requires-python >=3.11,<3.12`). We never
install upstream as a package; every upstream `.py` file was byte-compiled under 3.11 without
errors, and the files we import are tested.

## ADR-0005 — Court coordinates: two S×S halves, net at y = S
**Context.** The spec says "the court is square S×S, net at y = S/2, team A at y < S/2", but
its own example event has `court_xy: [4.1, 17.6]` (impossible inside 8.5×8.5), the calibration
check compares against `y = L/2`, and footvolley courts are two squares (Brazil 9×9 per side,
18×9 overall).
**Decision.** `court.size_m` = S = side of each square half (validated 8–9). Full court is
S × 2S: origin at the near-left corner (closest to the camera), x across, y away from the
camera, net at y = S = L/2, team A on the near side (y < S). Corner click order: near-left,
near-right, far-right, far-left.

## ADR-0006 — Net check uses a camera pose and the vertical net plane, not H
**Context.** Spec: "project the clicked net ends through H and compare with y = L/2; > 30 cm →
back to the user". H is the sand-plane homography, so it is only valid for points on the sand.
The net tops are 2.2 m up and land metres beyond the net (a unit test demonstrates this). That
check would fail on every correct calibration.
**Decision.** From the 4 corners we solve a pinhole camera (principal point at the image centre,
square pixels, no distortion; focal length + pose free; `cv2.calibrateCamera`). The ray through
each clicked net top is intersected with the vertical net plane y = S, and the error is
|height − `court.net_height_m`|. Threshold 30 cm (spec). We don't intersect with the
horizontal plane z = 2.2 m: tripods stand at roughly net height, where those rays are nearly
parallel to it (ill-conditioned; this was caught by a test). If the camera can't be solved we
fall back to the biased H check and label it `homography_only`.
**Known limit.** A wrong court-size choice is a pure scale error, only about 6% of the net height
(≈13 cm for 8 vs 8.5 m), so the check cannot catch it. The size must be chosen correctly.
The overlay also draws the projected net top next to the clicked points for a visual check.

## ADR-0007 — `ball.model` points at the upstream checkpoint until Phase 1
**Deviation.** The spec value is `weights/tracknet_footvolley_v1.pt`, the Phase 1 fine-tune,
which doesn't exist yet. `configs/pipeline.yaml` uses `weights/tracknet_best.pt` (upstream
beach-volley fine-tune, HF revision `b03107e`, sha256 `95f52d4c…39eb`). All other keys and
values are exactly the spec's.

## ADR-0008 — TrackNet input: median first; window from the checkpoint; safe loading
* **Upstream inference bug, not reproduced.** Both training paths (TrackNetV3 `dataset.py`,
  upstream `scripts/fast_dataset.py` used by `finetune_tracknet.py`) build
  `[median, f1 … f8]`, but upstream's inference `build_batch_tensor` builds `[f1 … f8, median]`.
  Our `build_batch` uses the training layout. It has not been validated on real footage yet:
  the first real video should A/B both layouts (TODO in the Phase 1 plan).
* **Window length.** The spec says "3 consecutive frames". The checkpoint has
  `seq_len = 8, bg_mode = concat` (27 input channels), so the window length is read from the
  checkpoint.
* **Non-overlapping windows** (upstream "stride-8" fast mode, as in TrackNetV3 `nonoverlap`),
  so every frame gets one heatmap. Unlike upstream, the trailing partial window is completed
  with the preceding frames instead of being dropped.
* **Heatmap → point** as the spec says (threshold 0.5, intensity-weighted centre of mass of the
  largest blob). Upstream uses threshold 0.3 and the bounding-box centre.
* **Security.** `torch.load(weights_only=True)` (upstream uses `False`, i.e. pickle code
  execution), plus the sha256 check against `weights/manifest.json` before loading.

## ADR-0009 — `ball.parquet` details and post-processing
* Columns are the spec's plus two additive debug columns: `conf` (raw heatmap peak) and
  `outlier` (detection rejected by the Kalman gate). Pixel positions are NaN when not visible.
  `vx, vy` are in **px/s** (image y down), taken from the Kalman state.
* Pixel thresholds (`ball.max_residual_px`, eval tolerance) are at 1080p and scale linearly
  with video height.
* Outlier gate: the spec's Euclidean residual (25 px @1080p) to the Kalman prediction, using
  upstream's gravity `BallTracker`, instead of upstream's 4σ Mahalanobis gate. Upstream's
  track logic is kept (accept while establishing, break after 3 rejections). We also reset after
  gaps longer than `ball.max_gap_frames`, so a stale prediction can't reject a reappearing ball.
  Gravity (upstream 0.5 px/frame² at 30 fps, 1080p) is rescaled by (30/fps)² · (h/1080).
* **Gap fill: stub.** Upstream has no gap fill ("never invent positions"); per the kickoff it is
  an identity stub with a TODO (Phase 1).
* **Bounce detection: stub** (needs player feet from the Phase 3 `players` stage);
  `is_bounce = False`, `court_x/court_y = NaN`.

## ADR-0010 — Rally stage = upstream FSM port; SERVE_READY in Phase 2
Upstream's streaming FSM (DEAD → SUSTAIN → RALLY with activation, sustained-flight and
max-velocity gates) is reusable and is wrapped unchanged. It maps to the spec states as
DEAD → IDLE/DEAD and RALLY → IN_PLAY. `rally.dead_after_lost_s` drives `dead_frames`.
Upstream's other gates are not spec config keys, so they stay as named constants in
`stages/rally.py` (upstream's tuned `pipeline.yaml` values: activation 3, sustain 3/15,
min rally 4 s, min confidence 0.4), rescaled from 30 fps. This is a temporary exception to
"all thresholds in config" so that `pipeline.yaml` keeps exactly the spec keys. They move into
config when the Phase 2 FSM with SERVE_READY (`serve_still_s`, `serve_timeout_s`) replaces
the port. Output has raw boundaries (no padding, no merging).

## ADR-0011 — torch from the PyTorch CPU index on Linux
`[tool.uv.sources]` sends torch/torchvision to `download.pytorch.org/whl/cpu` on
non-macOS platforms. That keeps CI and the lockfile free of ~3 GB of CUDA wheels; macOS wheels
are CPU/MPS anyway. A GPU worker/training box overrides it (e.g.
`uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`).
A proper `gpu` extra with uv conflict groups is planned for Phase 1 training.

## ADR-0012 — Own DAG runner instead of upstream's orchestrator
Upstream's orchestrator (`pipeline/orchestrator.py`) keys the cache on (first 64 KB of the video
+ size + stage config) only. Changing an upstream stage does not invalidate downstream, and it
has no `--from`/`--only`. Ours keys on: stage name, `code_version`, **hash of the stage's source
file**, its config sections, the sha256 of each upstream artefact, the video fingerprint, and
declared external inputs (court clicks). Layout: `outputs/<video_id>/<stage>/` + `_meta.json`,
plus `outputs/<video_id>/run.json` (timings, pipeline_version). Stub stages are skipped by
default and raise `NotImplementedError` when targeted. Runtime options (device, batch size,
interactivity) are deliberately not in the key.

## ADR-0013 — Video identity
`video_id = slug(stem) + "-" + sha256(size, first MiB, last MiB)[:8]`: cheap for multi-GB
files, and stable across renames of the same bytes in the hash part.

## ADR-0014 — Eval harness conventions
* Code in the `footvision.evaluation` package (typed, tested); `eval/` holds the manifest,
  annotations and results, as in the spec layout.
* Ball metric follows the TrackNetV3 protocol: TP / FP1 (visible but too far) / FP2 / FN / TN;
  P = TP/(TP+FP1+FP2), R = TP/(TP+FN). Tolerance 10 px @1080p, scaled with height, inclusive.
* CSV `Visibility`: spec/TrackNet scheme (1 visible, 0 not). Upstream's annotation tool writes
  1 = visible, 2 = not visible, 0 = unlabeled; supported via `ball_visibility: bvv`.
* `eval/results/*.json` is gitignored (one file per pipeline_version, reproducible from code +
  config + weights). Curated baselines can be committed explicitly later.
* Test-set guard: `assert_not_in_test_set()` for training code.

## ADR-0015 — API / infra skeleton
`[api]` extra (FastAPI, SQLAlchemy 2, Alembic, psycopg 3, redis, httpx). Compose host ports
default to 5433/6380/9100/9101 (`.env`) because 5432 is often taken locally. `/health` runs all
three checks and returns 200 or 503 with per-check detail. The MinIO check uses its
unauthenticated `/minio/health/live`. UUID primary keys (`gen_random_uuid()`). The initial
migration was hand-written to mirror `footvision/api/db.py`. `players.owner_user_id` and
`corrections.user_id` carry no FK until a users table exists.

## ADR-0016 — Pose extra uses rtmlib
`[pose]` = `rtmlib` (Apache-2.0, ONNX RTMPose, COCO-17) rather than the full MMPose stack
(mmcv builds are fragile on macOS/py3.11). Same RTMPose models as the spec. Revisit if
fine-tuning pose is ever needed.

## ADR-0017 — Pre-commit guards
ruff (lint + format), `check-added-large-files` (1 MB, to fit `docs/SPEC.pdf`),
`detect-private-key`, gitleaks, and a local hook that refuses videos/weights/`data/`.

## ADR-0018 — Spec kept as PDF + extracted Markdown
`docs/SPEC.pdf` is the authoritative spec. `docs/SPEC.md` is a machine extraction (the Hebrew
came out in visual order and was re-ordered word by word; tables lost their layout).

## ADR-0019 — Local dev note: iCloud-synced Desktop
On this machine `~/Desktop` is synced by iCloud, which sets the macOS `hidden` flag on files
inside dot-folders such as `.venv`. Python ≥ 3.11.x skips hidden `.pth` files, so the editable
install disappears. Workaround (local, not in git): real venv in `.venv.nosync/` (ignored by
iCloud), with `.venv` as a symlink to it. See README → Troubleshooting.
