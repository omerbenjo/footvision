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

## ADR-0020 — Additive config keys
The spec's `pipeline.yaml` lists the main thresholds; the algorithm text uses more values
("after 3 s", "speed spike", "less than 15% apart", "2 m from the net", the 30 cm line rule...).
Every such value is now an explicit key with the spec's number as default, so the rule "all
thresholds live in config" holds: `court.motion_*`, `ball.bounce_*`, `players.*` beyond the
five spec keys, a new `pose` section, `rally.dead_hold_s` / `still_max_speed_px_s` /
`serve_kick_min_speed_px_s` / `serve_zone_m` / `net_stop_dist_m`, `touches.occlusion_*` /
`body_part_margin` / `shark_max_net_dist_m` / `violation_min_prob` / `attribution_eps_px`,
and new `stats` and `insights` sections. Pixel thresholds are expressed at 1080p and scaled by
`height / 1080`. Keys have defaults, so older court/pipeline files still validate.

## ADR-0021 — Player tracking design
* **Detector:** RF-DETR COCO checkpoint, `person` class. Default `model_size: medium`: rfdetr
  1.13 marks `RFDETRBase` deprecated and Medium is the newer, more accurate checkpoint.
  Weights are fetched by `footvision weights pull` from the URL + md5 that rfdetr publishes,
  then pinned by sha256 in `weights/manifest.json` like TrackNet. Detection runs every
  `det_every_frames` (2) frames: about 6 frames/s on the M4 (MPS) for the medium model.
* **Tracker:** ByteTrack from `trackers` (Roboflow, Apache-2.0). supervision 0.32 no longer
  ships ByteTrack, so the spec's "ByteTrack from supervision" now lives in this package.
* **Selection:** spec "keep the 4 longest tracks per rally" is applied without rally
  boundaries (players runs before rally in the DAG, because bounces need player positions):
  the longest tracks are kept so that each side holds at most `max_per_side` (2) at once.
  Shorter overlapping tracks (ball kids, a referee walking through) go to `others.parquet`.
* **Slots:** A1/A2 are the team that starts on the near (camera) side, B1/B2 the far side. A
  slot follows its tracks, so a team keeps its letter when the teams change ends. A
  re-appearing track links to a free slot of the team on its side within `reid_max_gap_s` /
  `reid_max_dist_m` (spec); tracks starting together are matched jointly by minimum total
  distance (the spec's Hungarian, solved exactly by brute force on ≤ 4×4). A link with no
  re-ID evidence is flagged `reid_uncertain` for the review screen.
* **Names:** the user's name assignment (`manual/players.json`) maps detected slots to names and
  final slots. It is applied by stats/report, so assigning names never re-runs GPU stages.
  Previews are written by the full `players` run (first `preview_s` seconds), not by a
  separate 60-second run: the later full run hits the cache instead of tracking twice.
* **Privacy:** every detected person who is not a player goes to `others.parquet` and is
  blurred in clips.
* **Smoothing:** One-Euro on foot positions in court metres. A position that implies more
  than `max_speed_mps` is a tracking jump and is dropped. If the jump persists past
  `interp_max_gap_s`, the filter restarts there.
* Additive columns in `players.parquet`: `track_id`, `conf`, `interpolated`, `reid_uncertain`.

## ADR-0022 — Pose only around touch candidates; keypoints live in `pose.parquet`
Spec "Performance" runs pose only in ±10-frame windows around touch candidates. Because of
that, the `keypoints` column of `players.parquet` stays null. Keypoints are written to
`pose.parquet` (frame, player_id, keypoints[17×3]) by the `pose` stage. The touch layer is
split into `candidates` (kinematic candidates: direction or speed change, occlusion gaps),
then `pose`, then `touches` (keypoint-distance filter, NMS, attribution, body part, types).
That is the only order that makes the spec's performance rule possible.

## ADR-0023 — Camera-motion stage
`motion` compares ORB features outside the court (+1.5 m margin) every
`court.motion_check_every_frames` against the calibration frame. A RANSAC partial-affine
median shift above `motion_max_shift_px` marks the frame "moved" and stores the
image→reference transform. `CourtMapper` then maps with `H · A` from that frame on. The first
moved frame is reported as `needs_recalibration_from` (spec: ask the user to re-calibrate from
there) and is surfaced by the API status.

## ADR-0024 — Bounces and the spec rally FSM (replaces the upstream port, ADR-0010)
* **DAG:** `ball` (positions) → `players` → `bounces` (the complete spec `ball.parquet`, with
  `is_bounce`, `court_x`, `court_y`) → `rally`. Bounces need player feet, so they run after
  players.
* **Ball height:** at landing or at rest the ball's centre is `ball.radius_m` (0.11 m) above
  the sand. Mapping that pixel through the ground H would put a far-side landing about 0.7 m
  too deep. `CourtMapper.at_height(z)` maps the plane z = radius exactly, using the camera pose
  from calibration.
* **Speeds in m/s:** a pixel speed threshold that works for the near side misses far-side
  serves (the ball is small and moves toward the camera). So image speed is divided by the
  local pixel scale (`px_per_metre` at the ball's ground point). The thresholds are therefore
  `bounce_min_down_speed_mps`, `still_max_speed_mps` and `serve_kick_min_speed_mps`. This only
  means "m/s" near the sand, which is exactly where they are applied (rest, kick, landing).
* **Air contacts are not bounces:** a ball dropping onto a chest and rising has the image
  signature of a landing. A bounce is therefore rejected when the ball pixel is on a player's
  bbox (`bounce_bbox_margin`), or when the mapped landing is more than `bounce_max_out_m`
  outside the court, in addition to the spec's "not near a player's feet".
* **FSM:** exactly the spec's 4 states. SERVE_READY = ball still for `serve_still_s` within
  `serve_zone_m` of a baseline. Kick = speed ≥ `serve_kick_min_speed_mps`. Back to IDLE after
  `serve_timeout_s`, or when the ball moves for `serve_still_s` without a kick (picked up).
  IN_PLAY ends on a bounce (`ball_in` / `ball_out`), on `lost` (`dead_after_lost_s`), or when
  the ball comes to rest: `net` if within `net_stop_dist_m` of the net, otherwise in/out at the
  rest point (the bounce was missed). DEAD → IDLE after `dead_hold_s`.
* **Optional fallback start** on sustained flight (`fallback_min_flight_s`, default 0 = off).
  Between points players kick the ball back to the server, and those passes must not become
  rallies. The spec relies on SERVE_READY for exactly this reason.
* **Known limits:** a ball caught high in the net is not "on the ground", so it is classified
  only once it rests at the foot of the net. A pass to the server that starts from a ball
  resting behind a baseline looks like a serve. The touches stage still records it, and the
  eval rally IoU measures how often this happens.

## ADR-0025 — Touch layer details
* **Attribution distance** is in body heights: d = keypoint distance / bbox height, and
  `attribution_eps` = 0.05. The spec's raw-pixel formula would favour far players, whose pixel
  distances are smaller. The spec already normalises by bbox height for the candidate test.
* **Net crossing** comes from the sides of consecutive contacts: players' feet in court metres,
  and the landing point for the last touch. The spec's image test against the net-top line
  cannot tell sides apart with a camera above net height, because far-court ground also
  projects below the net-top line.
* **Viterbi:** state = (player, touches on this side). Hard rules: serving team, serve must
  cross, ≤ `max_touches_per_side`, no consecutive touch by one player. If the unconstrained
  argmax breaks a rule (double touch / too many touches) with posterior
  P_free / (P_free + P_legal) ≥ `violation_min_prob` (0.9), it is kept and closes the rally as
  a fault. Later touches are dropped, and the opponent of the faulting team wins.
* **Body part:** the spec's keypoint table, including the thigh row. `BodyPart.THIGH` is a
  fifth class. The spec's 4-class metric counts thigh as wrong unless annotated so.
* **Types:** serve; then attack if the touch crosses the net (or is the third on a side);
  reception = first on a side right after the serve; defense = first on a side after that;
  set = second on a side.
* **Landing points** for serves and attacks: the bounce for the last touch. Otherwise the
  receiving player's feet at the next contact (`landing_source: receiver`), which is where the
  ball arrived.
* **Pose missing** (small bbox, pose not run): the candidate test falls back to "ball inside
  the bbox", attribution falls back to bbox distance, and the body part is flagged low
  confidence.
* Additive fields: `Touch.touch_id/kind/probs/crosses_net/shark/body_part_low_confidence/
  landing_source`, `Rally.landing_xy/landing_line_dist_m/uncertain/fault`,
  `MatchEvents.court_size_m/low_reliability`.

## ADR-0026 — Stats, insights, wording and clips (Phase 4)
* **Names** live in `outputs/<video_id>/manual/players.json`: detected slot → {name, final
  slot}. It is an external input of `stats`, so renaming or fixing a team swap re-runs only
  `stats` and `insights`. A team letter swap remaps `serving_team` and `winner_team` through
  slot A1.
* **Uncertain rallies** (landing within `stats.line_uncertain_m` of a line) count in the
  score but are left out of every success percentage and every insight rule.
* **Insight rules:** one module per rule (`analytics/insights/`). Each rule returns facts, a
  score in 0..1, the rallies that illustrate it, and a he/en template. The strongest results
  are kept, at most one per (rule, subject), up to `max_insights`. Rules ask for at least
  `min_events` events. On a short match there may be fewer than `min_insights` insights. This
  is logged rather than padded with weak claims.
* **Wording:** templates always exist. If `insights.use_llm` is set and the optional `llm`
  extra is installed, Claude (`insights.llm_model`, structured JSON output, server-side
  fallbacks) rephrases them.
  * **Privacy:** the model sees only slot labels (A1..B2) and the numeric facts. Names are
    substituted locally afterwards. No video, images or names leave the machine.
  * **Numbers check:** a sentence that contains any number not in the rule's facts is
    discarded, and that insight falls back to its template.
  * **Failures:** any API failure (no credentials, rate limit, network, refusal, malformed
    output) falls back to templates and is recorded in `insights.json` → `wording.error`.
  * **Credentials:** `ant auth login` or `ANTHROPIC_API_KEY`.
* **Clips:** one per illustrating rally (up to `max_clips_per_insight`), padded by
  `clip_pad_s`. Encoding is H.264/yuv420p with faststart. Bystanders (`players/others.parquet`)
  are Gaussian-blurred in every frame, and a box is held for a few frames to cover the
  detector's stride. Without ffmpeg, clips are skipped and the report is still written.
* **Report:** `report.json` (for the web app) and a self-contained `report.html` (RTL for
  Hebrew). The HTML holds the score, insights with clips, per-player tables, and an SVG court
  with serve and attack landings. All user text is HTML-escaped.

## ADR-0027 — Evals and Phase 1 training tooling
* **Eval formats:** small CSVs per manifest entry (`rallies`, `touches`, `players`,
  `court_points`; see `eval/README.md`). Predictions come from `outputs/<video_id>/` or an
  explicit `run_dir`.
* **Rally IoU:** each annotated rally is scored against its best-overlapping prediction. An
  unmatched annotated rally scores 0.
* **Touches:** optimal one-to-one matching within ±3 frames (Hungarian). Attribution,
  body-part and type accuracy are computed over the matched touches.
* **ID switches:** CLEAR-MOT style, counted inside rallies only, using Hungarian IoU matching
  (≥ 0.5) per frame. The predicted id is the slot (A1..B2), because a partner slot swap
  corrupts stats even when the underlying track id is stable. Memory resets at each rally.
* **Court error:** image points mapped through the calibration and camera-motion mapper,
  compared with surveyed positions on the sand.
* **Training data:**
  * Pre-annotation exports interpolated and outlier points as "not visible", so the annotator
    confirms them rather than inheriting them.
  * Hard examples are windows inside rallies, ranked by the share of missing,
    low-confidence, interpolated or outlier detections.
  * Clips are cut with OpenCV frame numbering, the same numbering as `ball.parquet`, so the
    pre-filled CSVs line up. A `.source.json` sidecar names the source video.
* **Test-set guard:** checks path and content fingerprint, follows clip sidecars, and runs
  again at fine-tune time on the fingerprints stored in `dataset.json`.
* **Fine-tune:** the upstream script (WBCE loss) runs unmodified, launched as a subprocess
  on the GPU machine. The starting checkpoint must pass the weights-manifest sha256 check
  before the script loads it. The upstream script loads it with `torch.load(...,
  weights_only=False)`, which is acceptable only for that pinned, verified file.

## ADR-0028 — Product backend (API, queue, storage, users, privacy)
* **Flow and endpoints (spec table plus helpers):**
  * `POST /matches` creates the match with the 4 consents and returns presigned multipart
    upload URLs. `POST /matches/{id}/upload/complete` finishes the upload.
  * `GET /matches/{id}/frame` returns a frame for the click screen.
  * `POST /matches/{id}/calibration` returns an overlay to approve. With `confirm: true` it
    saves the clicks and queues the tracking preview. A net error above 30 cm is refused
    (spec).
  * `GET /matches/{id}/players/preview` and `PUT /matches/{id}/players` handle the player
    crops and name assignment.
  * `POST /matches/{id}/process`, `GET .../status` (per-stage progress) and `GET .../events`.
  * `PATCH /touches/{id}` records a correction and queues a stats + insights refresh.
  * `GET .../report` returns report.json with presigned clip links and each player's history.
  * Also: `GET /players/{id}/history`, `GET /matches`, `DELETE /matches/{id}`, `POST /users`,
    `GET /me`.
* **Preview:** the preview job runs the DAG up to `players` over the whole video rather than
  the spec's first 60 s. Every later step reuses that cache, so tracking is never repeated.
  The crops come from the first minute, as the spec says.
* **Auth:** bearer tokens. Only the token's sha256 is stored; the token is shown once
  (`footvision api create-user`, or `POST /users` by an admin).
  * A player sees matches they play in. A coach sees matches of the players they own. The
    uploader sees their own uploads. An admin sees everything.
  * Only the uploader (or an admin) changes a match.
  * An invisible match returns 404, not 403, so match ids don't leak.
* **Consent:**
  * All 4 players must consent explicitly. A minor needs a guardian's name and consent.
  * Training use is a separate consent per player. `matches.training_consent` is true only
    when all 4 agreed, and only those matches may feed training data.
* **Retention:** `footvision api purge-videos` runs daily. It deletes source videos older than
  `retention_days` (default 30) and keeps the processed data. A deleted source can no longer
  be re-processed. `DELETE /matches/{id}` erases everything for that match.
* **Storage:**
  * The browser uploads straight to S3 or MinIO with presigned part URLs. Parts are 64 MiB,
    grown as needed to stay within 10,000 parts.
  * Presigned URLs expire after 15 minutes.
  * Encryption at rest is a bucket and database setting (S3 SSE / MinIO KES, encrypted
    volume), not set in code.
* **Queue:** RQ on Redis with 2 retries. Stages are cached, so a retry resumes after the
  failing stage. Per-stage progress comes from the new `run_dag(on_event=...)` callback.
* **Reliability:** if a stage after `rally` fails, the match still completes with a
  degraded report (`matches.degraded` names the failed stage). That report has rallies,
  score and heatmaps but no touches or insights.
* **Corrections:**
  * Stored in final-slot space and applied in the `stats` stage (external input
    `manual/touch_corrections.json`). The model's own `match_events.json` stays untouched
    for evaluation.
  * Correction rows keep match, frame and touch key, and their touch FK is SET NULL. A
    re-run therefore never deletes training labels.
* **Portability:** models use JSONB, ARRAY and UUID on Postgres and JSON on SQLite, so the
  API tests run without Docker. Migrations stay Postgres-specific, and a test renders them
  offline.
* **Notification:** an optional webhook (`NOTIFY_WEBHOOK_URL`) receives
  `{match_id, status}` when a job ends.

## ADR-0029 — Third-party Roboflow datasets

**Context:** the user found public Roboflow Universe datasets of footvolley and beach volleyball
broadcasts. The
first is `henrique-gomide-phd/footvolley-ball-detector`, v3, MIT, ball boxes only. Its
published model is YOLOv8s (Ultralytics, AGPL), which we do not use. The data can be used.

**Decision:**
* **Format:** exports are read as COCO JSON. They are stored under `data/roboflow/<name>/`,
  which is gitignored with the rest of `data/`.
* **Inspection first:** `footvision train inspect-coco` runs before an export is used.
  * File names don't identify originals. Augmented copies share a stem, and several videos
    are exported as `frame0001...`. So copies are grouped by stem, boxes within
    `coco_copy_box_tol_px`, and thumbnail correlation of at least `coco_copy_min_corr`.
  * Consecutive-frame chains also require correlated thumbnails.
  * Held-out frames with a near-identical train frame are counted, since they inflate the
    published validation scores.
* **Baseline:** `footvision eval coco-ball` scores one image per original. It uses our ball
  counts (10 px at 1080p) after un-stretching frames to 16:9. A looser variant, "predicted
  centre inside the box", is reported alongside.
* **Attribution:** an MIT dataset keeps its copyright notice (the export's README) next to
  any derived data or weights.

**Findings for footvolley-ball-detector v3:**
* **Images:** 2,384 images from 1,001 originals: 692 train, 193 valid, 116 test. Each
  train image has 3 exposure copies.
* **Ball labels:** 873 boxes on 860 originals, plus 141 frames with no ball. Median size
  is about 21 px in the 640×640 stretched frame, roughly 2.5% of the frame width.
* **Source:** all frames are TV broadcasts (Brazilian leagues, elevated side view, zooms,
  overlays). None is from the product angle behind the baseline. Two of the source videos
  are YouTube uploads, so the uploader's MIT licence may not cover the footage itself.
* **Sequences:** 20 chains of at least 8 consecutive frames, 331 frames in total. That is
  far from the spec's TrackNet set of about 5,000 frames, so the data mainly suits a
  per-frame detector.
* **Leakage:** 33 held-out originals (16 test, 17 valid) have a near-identical train frame.

**Zero-shot baseline:** RF-DETR medium, COCO `sports ball`, top detection per frame, all
1,001 originals.
* **All originals:** best F1 is 0.56 at confidence 0.1 (P 0.52, R 0.59). On the test split
  alone F1 is 0.68.
* **Wrong-object picks:** at 0.05, 429 frames pick the wrong object against 378 correct
  ones. The detector knows a ball, but not the footvolley ball in broadcast clutter.
* **Next step:** fine-tune on the train originals, then re-measure on test with the same
  command. Spec target: F1 ≥ 0.85.

**Findings for court-keypoints v4** (`practica-keepcoding-norena`, Public Domain):
* **Images:** 4,166 images from 1,770 originals, drawn from 7 World Footvolley broadcast
  clips. The splits are by clip (test = video_01, valid = video_11).
* **Keypoints:** 6 per instance: 4 corners and 2 net posts.
  * The camera sits at the sideline by the net, so the near corners are almost never
    labelled.
  * Most instances have 3 labelled points; 385 have 4.
* **Frame numbers:** these are not consecutive frames, since the score jumps between them.
* **Use:** a possible start for automatic court calibration of side-view broadcasts. It
  does not fit the product angle, and the MVP keeps the manual clicks.

**Findings for beach-volleyball-players-teams** (`masters-jzkco`, CC BY 4.0):
* **Images:** 7,660 images from 5,060 originals. The augmentation is a horizontal flip, so
  copy grouping also tries mirrored boxes and pixels.
* **Labels:** about 19.9k player boxes. `player_a` is the far team (median 52 px) and
  `player_b` the near team (75 px). Referees and crew are not labelled.
* **Angle:** beach volleyball broadcasts from an elevated camera behind the baseline. This
  is the closest match to the product angle.
* **Zero-shot result:** the players stage's RF-DETR medium (COCO person) on the 517 test
  originals, at the operating threshold 0.4, IoU ≥ 0.5:
  * recall is 0.967 overall: 0.954 for the far team, 0.980 for the near team;
  * all 4 players are found in 88% of frames;
  * there are 6.1 extra detections per frame, which the court filter has to remove.
* **Attribution:** CC BY needs credit to the dataset authors on any derived weights.

**Player-only detector:** `footvision train detector` turns the beach volleyball export into a
one-class `player` set (symlinked images under `data/training/players/`) and fine-tunes
RF-DETR with its own trainer, the `train` extra (`rfdetr[train]`).
* **Licences:** the added packages are Apache-2.0, MIT or BSD. `roboflow` caps
  `typer<0.26`, so typer resolves to 0.25.
* **Goal:** keep referees, crew and crowd out of the detector, instead of only out of the
  court filter, and lift recall on the far team.
* **Speed:** the smoke run on MPS (40 images, 1 epoch) works at about 2 s per image, or
  about 3.4 h per full epoch. Real runs need a GPU.
* **Test split:** the export's test split is never trained on. It gives the comparison with
  the zero-shot numbers above.

**Consequence:**
* These broadcast datasets can add variety to detector training. They do not replace the
  test set filmed at the product angle (ADR on eval data).
* Thresholds live under `training.coco_*` in `configs/pipeline.yaml`.

## ADR-0030 — Players stage uses the fine-tuned player detector

**Context:** ADR-0029 trained RF-DETR medium on the beach volleyball export (CC BY 4.0) as one
`player` class. The run used `training/colab/train_players_rfdetr.ipynb` on a Colab T4 for 10
epochs, with batch 4 × 4 accumulation and lr 1e-4. The best checkpoint is
`checkpoint_best_total.pth` (sha256 `f23d4015…`). On the valid split it reached F1 0.99 after
the first epoch. mAP50-95 rose from 0.76 to 0.81 by epoch 9.

**Result on the 517 test originals** (never trained on), IoU ≥ 0.5, `eval coco-players`:

| threshold | model | recall | far team | near team | all 4 found | extra / frame |
|---|---|---|---|---|---|---|
| 0.4 | COCO person (before) | 0.967 | 0.954 | 0.980 | 88.4% | 6.10 |
| 0.4 | fine-tuned player | 0.989 | 0.986 | 0.991 | 95.7% | 0.06 |
| 0.2 | COCO person (before) | 0.979 | 0.974 | 0.983 | 92.5% | 10.68 |
| 0.2 | fine-tuned player | 0.993 | 0.991 | 0.994 | 97.1% | 0.12 |

**Decision:** the players stage loads the fine-tuned checkpoint.
* **Config:** `players.weights_file` (under `weights/`), `players.weights_sha256` and
  `players.class_name: player`. The stage refuses a file whose sha256 differs. Setting the
  first two to null and `class_name` to `person` returns to the COCO checkpoint from
  `weights pull`.
* **Classes:** a fine-tuned checkpoint predicts the index into its own `class_names`
  (`player` = 0). A COCO checkpoint predicts COCO ids (`person` = 1).
* **Threshold:** `det_conf` stays 0.4.
* **Loading:** checkpoints load with weights-only unpickling (rfdetr's default).

**Limits:**
* The test frames come from the same export as the training frames: same broadcasts and the
  same labelling rules. Footvolley footage at the product angle has not been checked yet.
* The file is not in `weights pull`. Each machine needs a copy at
  `weights/players_ft/rfdetr-medium-players.pth`.
* Shared weights must credit the dataset (CC BY 4.0, masters-jzkco).

## ADR-0031 — Ball-only detector training set

**Context:** the zero-shot ball baseline (ADR-0029, COCO `sports ball`) has F1 0.68 on the test
split of footvolley-ball-detector v3 (MIT). The spec target is 0.85. That export is the only
footvolley ball data we have.

**Decision:** build a one-class `ball` set from it with `train detector` and fine-tune RF-DETR
medium on Colab (`training/colab/train_ball_rfdetr.ipynb`, 20 epochs).
* **Twins:** a train frame is dropped, with its augmented copies, when its original is
  near-identical to a valid or test original (`twin_pairs`, the `coco_twin_*` thresholds).
  That removes 138 train images and leaves no twins. Valid and test stay unchanged
  (193 / 116 images), so the test score can be compared with the baseline.
* **Resolution:** the input is 640 px instead of the default 576. The ball is about 21 px in
  the 640 px frames, so the image is not shrunk.
* **Loading:** fine-tuned checkpoints load with `RFDETR.from_checkpoint`, which keeps their
  class names and resolution. Loading through `pretrain_weights` silently rebuilt the model at
  576. The players stage uses the same path.

**Open:** the pipeline's `ball` stage is TrackNetV3, which needs runs of consecutive frames.
This export has few such runs (20 chains of ≥ 8 frames), so it cannot fine-tune TrackNet.
A single-frame ball detector could serve as pre-annotation for product footage, or as a
second source next to TrackNet. That choice waits for the test result.

## ADR-0032 — TV broadcasts as input: scoreboard, replays, points

**Context:** the user's matches come from TV broadcasts, not the fixed camera behind the
baseline in the spec. The first sample is an FTV Live "React" re-stream of the Estação Open
Itacaré final, 44 min, 1080p60.
* **Main camera:** a side view from the net post that pans with play. Rallies are shown live
  from it.
* **Replays:** after each rally comes a transition graphic (a logo disc), then replays from
  other wide cameras and close-ups, then the transition again.
* **Scoreboard:** fixed in the bottom-left corner.
* **Kit:** all four players wear the same kit.
* **Overlays:** the streamer's webcam covers the bottom-right corner.

The user confirmed that broadcasts usually have a transition before replays, and that
operators mistype scores and then correct them.

**Decision:** a `broadcast` module turns a broadcast into a list of points before any
tracking.
* **Layout, once per broadcast source** (`configs/broadcast/<name>.yaml`):
  * the scoreboard boxes;
  * overlay masks;
  * a reference moment;
  * 1–3 moments that show the transition.
* **Scoreboard:** read with PaddleOCR's recognition model through `rapidocr-onnxruntime`
  (Apache-2.0, `broadcast` extra). A crop is re-read only when its pixels change, which comes
  to about 8.5k OCR calls for 44 min at 5 frames/s. A score counts once it has stayed on
  screen for `min_state_s`, and a short run between two runs of the same score is a glitch.
* **Operator typos:** `score_chain` keeps the sequence of states that only rises (or resets for
  a new set) and stays on screen longest. A typo shows for seconds, the corrected score until
  the next point. On the sample, 4-8, 4-9, 3-9, 5-8 resolves to 4-8, 5-8. States left out, and
  jumps of more than one point, are listed for review rather than guessed.
* **Replays:** transition frames are recognised by the transition's flat colours, learnt from
  the example moments. On the sample, wipe frames have a wipe share of 0.4 or more, and play
  frames below 0.2.
* **Live and replay footage:** footage between two transitions is a replay when it is short
  (`replay_max_s`) and follows live footage; everything else is live.
* **When the score changes:** on the sample, the board changes near the end of the live
  rally or early in the replay. Two rallies sometimes follow each other with no transition.
* **Rally window:** a point's rally is the live footage between the previous score change and
  this one. When the change falls inside a replay, the window ends where the replay starts.
  Replays are never part of a window, so each rally is counted once.
* **Flags:** windows shorter than 3 s or longer than 90 s are flagged.
* **Unseen set points:** a set's final point is usually never on the board. It is added as
  inferred, with the set leader as winner, and flagged.
* **Re-runs:** per-frame readings are saved to `timeline.json`, and `--reuse` re-analyses
  them without decoding the video again.
* **Result on the sample:** 58 points; set 1 has 29 and set 2 has 30. The match's first and
  last points are missing: the video starts at 0-1, and 13-18 shows for under 2 s. 10 points
  are flagged and 11 board states are ignored. Most windows are 15–35 s.
* **Thresholds:** they live under `broadcast:` in `configs/pipeline.yaml`.

**Open:**
* The rally windows still have to be checked against the user's annotations.
* Main-camera detection inside a window, and court calibration for the panning side camera,
  come next. The court keypoints set (ADR-0029) is a side view and becomes relevant.

## ADR-0033 — Court keypoint model for the panning side camera

**Context:** attack zones need the landing point in court metres. The side camera pans and
zooms, so one set of clicks per match (ADR-0005) does not hold. *court keypoints* v4
(Roboflow Universe, practica-keepcoding-norena, Public Domain) marks 6 points on side-view
footvolley:
* the 4 court corners;
* the base of the 2 net posts.

It has 4,166 images and is split by source video: train has 4 videos (1,198 originals, each
in 3 photometric copies), valid has 1 video and test has 1 other. Roboflow stretched every
16:9 frame to 640x640.

**Decision:** `train court-set` writes `data/training/court/` and `court_keypoints.zip`
(about 430 MB). `training/colab/train_court_keypoints.ipynb` trains on it.

The set:
* Frames are resized back to 960x540, so the points sit where they are in a real frame.
* Points are renamed far_/near_: "top" in the export is the far sideline.
* A point outside the frame is unlabelled. This drops near-post labels clamped to the bottom
  edge: train 3,147 → 2,421, test 224 → 71.
* Images without any labelled point are dropped (12 train, 1 test).

The model:
* torchvision ResNet-34 (BSD-3, ImageNet), plus 3 transposed convolutions.
* It outputs one heatmap per point at stride 4.
* A peak below 0.3 means the point is not visible.
* Loss: CenterNet focal loss. A weighted MSE collapsed to a flat heatmap (about 0.1
  everywhere) in a local check.
* It is chosen over Keypoint R-CNN. There, the "object" would be the whole court, and its
  56x56 heatmap over a 960 px box is too coarse.

Training:
* Augmentation: left-right flip with left/right swapped, a small shift, zoom and rotation,
  and colour changes.
* Model selection uses valid. Test is scored once, at the end.
* Local check before Colab: 600 train images, 8 epochs, on MPS. On valid, the far post was
  found in 100% of frames (2.9 px mean error), the far corners in 70–90% (about 4 px). The
  near post was in place (4–8 px), but its peak was still below the threshold. There were no
  false alarms.

**Open:**
* **Geometry.** Visible points are usually the 2 posts plus 1–2 far corners. The near corners
  are seldom in frame (train: 150–165 of 3,582). The far corners and the far post lie on one
  line, so these points alone do not fix a homography. The plan is a pinhole camera with
  unknown focal length and principal point at the image centre: 7 unknowns, against 8
  equations from 4 points. It is not built yet; it waits for the model's accuracy.
* **Our broadcasts.** The training footage is daytime, from a camera behind the net line. The
  user's broadcast is at night, from a camera at the post. A few dozen user-labelled frames
  may be needed.

## ADR-0034 — Scoreboard digits by template; checked against the broadcast

**Context:** the user doubted the broadcast analysis. I read the scoreboard by eye every 5 s
over the whole sample (44 min) and every 1 s in a messy stretch, then compared.

The OCR (ADR-0032) misread this font:
* `0`: often no reading at all. The opening 0-0 was lost, so the first point was missed.
* `6` and `8`: sometimes no reading. 3-6 was lost (reported as a 3-5 → 3-7 jump). 5-8 was
  lost too, and the score chain then took the operator's typo 4-9: two points were credited
  to the wrong team.
* `7`: sometimes read as `1`.
* A video player's red progress bar, drawn over the board in the re-stream, broke readings.

On 1,869 frames with a known score, the OCR gave 1,447 right, 72 wrong and 350 unread.

**Decision:** `broadcast/digits.py` reads every number by template.
* **Shapes:** each number crop is split into digit shapes. Red overlay pixels are
  inpainted first.
* **Templates:** shapes from this broadcast's confident OCR reads (conf ≥
  `digit_boot_conf`, same digit count). A shape is the vote of its `digit_k` nearest
  templates, by correlation. A best match below `digit_min_corr` is unreadable, never
  guessed.
* **Storage:** the first pass keeps every read crop's shapes in `crops.npz` next to
  `timeline.json`, so `--reuse` re-reads without decoding the video.
* **Fallback:** with no templates, the OCR values stay. The report says which reader was used.

Two fixes in the same pass:
* A score seen in n samples lasted n / `sample_fps` s, not (n−1) / `sample_fps`. The final
  13-18 was on screen for 1.6 s and was being dropped.
* **Rally window:** the rally is the latest stretch of live footage of at least
  `rally_check_min_s` before the score changed. When the board was updated only after the
  replay, the window used to be the instant between the replay and the change.

**Result on the sample:**
* Templates gave 1,635 right, 5 "wrong" and 229 unread. The 5 are my own 5-s grid near score
  changes.
* All 61 points are found, with the score sequence equal to the manual reading. Set 1's last
  point (12-18) is never shown, so it is inferred and flagged.
* 6 points are flagged.

**Open:**
* **Rally windows hold the rally, but are wide.** In a frame check (start, middle and end of
  every window), many windows also hold close-ups and dead-ball time between rallies.
  Telling the main side camera apart from other shots comes next, before any attack
  analysis.

**Local viewer:** `cd web && npm run dev`, then http://localhost:5173/#/local. It is
dev-only and needs no API or login. It shows:
* the score;
* every point on the video;
* the user's right/wrong marks, written to `outputs/<id>/broadcast/review.json`.

## ADR-0035 — Manual attack tags per point; ball detector result

**Context:** automatic attack detection needs the main-camera shots, player tracks, the court
and the ball, and none of these is ready for broadcasts yet. The user wants the per-player
attack report now, and chose manual tagging in the local viewer while the automatic pipeline
goes on. The tags also serve as ground truth for it later.

**Decision:** the local match page has a tag panel under each point.
* **Players:** 4 players, split from the team names ("A e B"); names can be edited.
* **Each attack:** a player and an outcome. The outcome is one of:
  * a zone 1–6 on a mini court (rows 4-5-6 deep, 1-2-3 short; columns line / middle / cross);
  * out or net;
  * a free ball;
  * a shark attack with its landing zone.
  A "dug" flag marks attacks the defender touched (the zone is where they touched it).
* **Every attack counts**, including attacks that were dug and the rally went on (the user's
  rule). A point holds any number of attacks, in order.
* **Net fouls** (signalled by the referee) are one optional player per point.
* **Storage:** `outputs/<id>/broadcast/tags.json` (gitignored), via the dev-only `/local-data`
  middleware.
* **Summary (`web/src/lib/tags.ts`, `summarise`):** per player, the count per zone, out, net,
  free ball, shark and net fouls. Percentages are of the player's attacks (zones, out and net).
  The assumptions below are stated on the page and wait for the user's confirmation:
  * an attack "won the point" when it is the last tagged action of the point and the
    attacker's team won the point on the scoreboard;
  * shark and free ball are not in the percentage base.

**Ball detector (ADR-0031 result):** RF-DETR medium fine-tuned on Colab, 16 epochs (sha256
`125b7117…`, kept at `weights/ball_ft/rfdetr-medium-ball.pth`, not in `weights pull`). It
credits footvolley-ball-detector v3 (MIT). `eval coco-ball`, 10 px rule:

| split | frames | COCO sports ball (before) | fine-tuned, threshold 0.2 |
|---|---|---|---|
| test | 116 | F1 0.684 (P 0.628, R 0.750) | F1 0.957 (P 0.957, R 0.957) |
| valid | 193 | F1 0.749 | F1 0.938 |

The test score is above the spec target of 0.85.
* **Limit:** the test frames come from the same export as the training frames, so the same
  cameras and labelling rules. Broadcast footage has not been checked.
* **Open:** the ball stage is still TrackNetV3. Whether to use this detector as a second
  source or for pre-annotation is still open.


## ADR-0036 — Rally windows from main-camera shots (automatic tagging, step 1)

**Context:** the user asked for automatic attack tagging, with the system guessing the player
inside a team and flagging when it is unsure. Attacks can only be found in live footage
from the main side camera. The wipe-based windows (ADR-0034) missed rallies:
* **Late board updates:** operators often update the board after the replay. The live
  footage between the replay and the change is then the next point's pre-serve, not the rally
  (point 1-3: window 3:09–3:17, real rally about 2:37–3:01; also 1-6).
* **Cuts inside the window:** close-ups and other cameras appear within a window. One replay
  had no closing wipe (3:32–3:42).

**Decision:** `broadcast shots` classifies one frame per second as main camera or not.
* **Model:** a logistic regression on ImageNet ResNet-18 features (torchvision, BSD). It is
  fitted per broadcast source from labelled seconds
  (`data/annotations/<video>_shots.txt`, lines `<start>-<end> M|O [step]`).
* **Live footage:** main camera, outside wipes and wipe-bounded replays. Stretches are joined
  across gaps of up to 2 s, and stretches shorter than 3 s are dropped.
* **Per point:** the stretches between the previous score change and its own are kept in
  `points.json` as `live`; automatic tagging reads all of them. The displayed rally window
  is the longest stretch. A point with no main-camera footage keeps its old window and is
  flagged.

**Check (Estação Open final):**
* **Labels:** 321 hand-labelled seconds, M = the wide main side camera from either side.
  * Training sheets: 0–896 s every 4 s. Blocked 5-fold CV: 1 error (a zoomed main shot).
  * Held out: 1602–1982 s every 4 s. 1 error in 96 (a frame inside a transition).
* **Windows:** points 1-3 and 1-6 now hold the rally. All 61 points have main-camera footage.

**Limits:**
* **Main-camera replays:** a replay from the main camera with no wipe pair around it is
  counted as live (one seen, 29:10–29:30, wipe-bounded and so excluded).
* **Live cuts to other cameras:** these are lost to the analysis.
* **One classifier per broadcast source:** another broadcast needs its own labels (about
  200 seconds).

## ADR-0037 — Players and ball on live footage (automatic tagging, step 2)

**Decision:** `broadcast detect` runs the fine-tuned player detector (ADR-0030) and the ball
detector (ADR-0035) on each point's live stretches.
* **Input:** 10 frames a second from the 1080p original, with the layout's overlay boxes
  blacked out.
* **Kept:** up to 12 player boxes (conf ≥ 0.3) and 5 ball boxes (conf ≥ 0.1) per frame.
* **Output:** one JSON file per point under `outputs/<id>/broadcast/detections/`. Points
  already done are skipped, so the run can resume.
* **Cost:** about 0.31 s per frame on MPS for both models: 1,221 live seconds, about an hour.

**First look (point 1-3):**
* **Players:** the main camera follows the ball and often shows one half, so 2–3 players are
  in frame. The referee by the near post is detected as a player.
* **Ball:** the ball detector fires on the blacked-out logo box (conf about 0.8) and on round
  shapes in the crowd. Filtering happens in tracking: boxes inside a mask are dropped, and so
  are boxes that do not move.

**Court geometry is the next blocker.** court keypoints v4 is filmed from the same kind of
camera position as our broadcast (at the net line, behind the near post, referee in
front), but by day. The full Colab run is needed before zones and the 1.5 m rule can be
measured.

## ADR-0038 — Court from a panorama of the main camera (automatic tagging, step 3)

**Context:** zones and the 1.5 m rule need court positions for every detection frame. The
main camera pans and zooms all the time, and usually shows half the court, so the four
corners are rarely in one frame. Court keypoints (ADR-0033) are filmed by day; our match is
at night. Blue court lines alone were too sparse to calibrate single frames.

**Decision:** the main camera stays on one tripod and only pans and zooms, so its frames are
related by homographies (`footvision/broadcast/pano.py`, `broadcast pano`):
1. **Seconds:** each live second (960x540, overlays masked) is matched to a reference
   second with SIFT, a ratio test and RANSAC (≥ 40 inliers). When that fails it is matched
   through the previous second, else through a recent keyframe.
2. **Panorama:** the registered seconds are averaged into one image of the whole court
   (`pano/mean.jpg`).
3. **Court:** its four corners are marked by eye on the panorama, once per match
   (`broadcast court --corners`). That gives one homography from the reference frame to court
   units: x from -1 to 1 along the length (net at 0), y from 0 (near sideline) to 1 (far
   sideline). `pano/court.jpg` draws the lines back for checking.
4. **Frames:** each detection frame (10 fps) is matched to the nearest registered second
   (≥ 30 inliers), else to the previous frame (`pano/frames/<point>.npz`).

The net plane is the court's x = 0, projected through the reference frame. The camera
stands at the net line, so it projects close to a line in the image. A ball's side of the
net comes from that line, which works for a ball in the air too.

**First match (OBOKqIG2syQ):** about 99% of live seconds registered (reference second 135).
The projected near sideline and baselines match the visible lines.

**Limits:**
* **Far sideline:** it is hard to see on the panorama. It was placed from the baselines and
  the net midpoint, and the far post lands at y ≈ 1.3, so the court may be drawn too
  shallow.
* **Half-court length:** `court_half_m` is assumed to be 9 m. This was not checked for this
  tournament; the spec allows 8–9 m. It only scales the distance from the net.
* **No checks for other cameras:** registration fails on other cameras and on replays.
  Those are already outside the live stretches (ADR-0036).
* **Supersedes** ADR-0037's plan to wait for the court keypoints model.

## ADR-0039 — Attacks from detections on the court (automatic tagging, step 4)

**Decision:** `broadcast attacks` (`footvision/broadcast/attacks.py`, `autotag.py`) writes
`tags_auto.json` in the tag screen's format. Each attack carries its time and the reasons it
may be wrong. The local viewer shows it next to the manual tags (toggle "התיוג שלי /
אוטומטי"), and a point's suggestions can be copied into the manual tags.

**Per live stretch:**
1. **Ball:**
   * Candidates are dropped when they are unsure, the wrong size, inside an overlay, or at a
     spot that recurs in the image or on the panorama (crowd heads, logos).
   * A Viterbi pass then picks one ball per frame (confidence against image speed).
2. **Crossings:** consecutive tracked frames on opposite sides of the net.
3. **Sender:** the player on the sending side whose box is closest to the ball in the second
   before the crossing. Their feet give the distance from the net:
   * ≤ 1.5 m: an attack;
   * further: a free ball;
   * behind the baseline on the first crossing: the serve.
4. **Outcome:**
   * the nearest receiving player the ball reaches: dug, zoned where that player stands;
   * else the ball's lowest point on the receiving side: a zone or out.
   * Zones are those of the tag screen: 1–3 short, 4–6 deep; line / middle / cross from the
     attacker's lateral side.

**Per match:**
* **The serve:** the first crossing of a point's rally window is taken as the serve and not
  tagged.
* **Team sides:** voted per set. The serve belongs to the previous point's winner. An attack
  that lands untouched in the court and ends the point belongs to the winner. Sides change
  every 6 points.
* **Player inside a team:** guessed from the side of the court they stand on and always
  flagged ("איזה מבין שני השחקנים: ניחוש").
* **Dug or not:** from the rally, not from the touch rule alone. An attack is dug when the
  ball crossed back later in the rally. It is not dug when it was the rally's last crossing
  and the attackers won the point on the scoreboard. Otherwise the touch rule decides. On its
  own the touch rule marked all 17 winning last attacks as dug, because a ball landing next to
  a receiver counted as touched.

**Also flagged:**
* a weak side vote, below 2:1 or fewer than 3 votes ("איזו קבוצה: לא בטוח");
* a distance from the net within 0.5 m of the 1.5 m limit.

**First match (OBOKqIG2syQ, 61 points):**
* **Crossings:** 272 found (241 inside rally windows). Senders were found for 124 of them
  (32 attacks, 82 free balls, 10 serves); the other 148 have no sender.
* **Tags written:** 100.
  * free balls: 69;
  * zone attacks: 28, of which 9 ended the point;
  * out: 3.
* **Team sides:** team 0 started on the left in both sets (votes 21:10 and 24:8). Votes
  agree best with a side change every 6 points: 71% of votes, against 56–59% for 4, 5, 7,
  8 or no change.
* **Team colours:** both teams wear the same blue shirt, so colour cannot tell them apart.
* **Player inside a team:** the guess is biased. Per player: 47 / 10 within one team and
  29 / 14 in the other. Per-player counts are not usable yet.

**Status:** not measured against manual tags. On point 1-11 a shark attack tagged by hand
(zone 6) was not found as an attack. Many crossings have no sender, mostly serves seen after
the kick. Accuracy needs manually tagged points as ground truth before the counts are used.
