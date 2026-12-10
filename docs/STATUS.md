# Status against the spec

Last updated: 2026-12-08 (branch `mvp`).

**Summary:** all the code the spec describes for the MVP exists and is tested: Phases 0–4,
the backend and the web app. Testing so far uses synthetic video, synthetic events and fake
services. **No accuracy number has been measured**, because the repository has no
footvolley recordings or annotations yet. The gates below therefore read "ready to
measure", not "passed".

## Metric gates (spec "Success metrics and evaluation")

| Component | Metric | MVP target | Status | What it needs |
| --- | --- | --- | --- | --- |
| Ball | F1 at 10 px @1080p | ≥ 0.85 | harness ready (`eval ball`) | 3 annotated test videos, plus ~5,000 annotated training frames from ≥ 6 videos for the fine-tune |
| Rally segmentation | mean IoU | ≥ 0.85 | harness ready (`eval rally`) | rally boundaries for the test videos |
| Touch detection | F1 within ±3 frames | ≥ 0.80 | harness ready (`eval touches`) | touch annotations (frame, player, body part, type) |
| Attribution | accuracy | ≥ 0.85 | harness ready | same annotations |
| Body part | 4-class accuracy | ≥ 0.75 | harness ready | same annotations (thigh is a 5th class, ADR-0025) |
| Player tracking | ID switches per rally | ≤ 0.2 | harness ready (`eval players`) | per-frame boxes with fixed ids |
| Court mapping | error on check points | ≤ 30 cm | harness ready | measured marks on the sand (`court_points`) |
| Processing time | GPU-minutes per match-minute | ≤ 1.5 | **not met on the dev Mac** | a CUDA GPU run (see below) |
| Insight usefulness | players rate ≥ 3 of 5 insights useful | ≥ 3/5 | not measured | real matches and real players |

**Throughput measured on synthetic 1080p60 video, Apple M4 over MPS** (`docs/BASELINE.md`):
* Ball: 2.7 minutes per video minute.
* Players: RF-DETR medium runs at about 6 detections/s. With detection every 2nd frame at
  60 fps, that is about 5 minutes per video minute.

The M4 is not the target hardware; a CUDA GPU is expected to be far faster. Levers if it is
still slow:
* `players.det_every_frames: 4` or a smaller RF-DETR.
* fp16 TrackNet.
* Overlapping decode with inference.

## Spec items

| Item | Status |
| --- | --- |
| DAG with per-stage cache, partial re-runs, `pipeline_version`, stage timings | done |
| Pre-check: < 50 fps or < 1080p gives a low-reliability report | done |
| Court calibration (4 corners, 2 net tops, 8/8.5/9 m, overlay, net check ≤ 30 cm) | done (CLI tool + web) |
| Camera moved: ask to re-calibrate from that frame | detected and compensated (affine). API and web show the frame. Re-clicking replaces the single calibration rather than adding a second segment (ADR-0028) |
| Ball: TrackNetV3 plus gravity Kalman | done (upstream weights). The fine-tune needs footvolley annotations |
| Players: detection, tracking, slots, re-id, heatmaps | done (RF-DETR fine-tuned on one `player` class, ADR-0030, + ByteTrack, Apache-2.0; no Ultralytics/AGPL) |
| Bystander blur in clips | done |
| Bounces and landing at ball height | done |
| Rally FSM with SERVE_READY and end reasons; landing within 30 cm of a line is uncertain | done |
| Touch candidates, pose only around them, verification, attribution with rules (Viterbi) | done |
| Body part (incl. thigh), touch types, shark attack, net crossing | done |
| Stats engine (layer 2) and 5 insight rules (layer 3), 3–5 strongest | done |
| LLM wording: numbers only, no images or names sent | done (Claude, numbers check, template fallback) |
| Clips per insight | done |
| Report: summary, insights + clips, court map, heatmaps, landings, history | done (`report.html` + web) |
| Review: correct a touch, saved as a training label, stats refreshed | done |
| API endpoints (spec table) | done, plus upload-complete, frame, list, delete, users |
| Queue + GPU worker with retry, progress per stage, notification | done (RQ, optional webhook) |
| S3 multipart upload with presigned URLs, short expiry | done |
| Users and permissions (player / coach / admin) | done (bearer tokens) |
| Consent of all 4, guardian for minors, separate training consent | done |
| Retention: source video deleted after 30 days, processed data kept | done (`footvision api purge-videos`) |
| Late-stage failure still gives a report (rallies + heatmaps) | done (degraded report) |
| Encryption at rest | infrastructure setting (bucket SSE / encrypted DB volume); documented, not code |
| Phase 1 tooling: pre-annotation, hard examples, dataset, fine-tune, test-set guard | done |
| Phase 5 technique analysis | post-MVP (not started, by spec) |
| Israeli privacy-law review before opening to external users | open (legal, not code) |

## Blocked or waiting on the owner

* **Footage and annotations:** these unlock every accuracy gate and the TrackNet fine-tune.
* **A CUDA GPU** to measure processing time against the target.
* **Docker Desktop** is paused, so the backend has been tested on SQLite with fakes. Run
  `docker compose up -d && uv run alembic upgrade head` once to check the real Postgres,
  Redis and MinIO path.
* ~~CI workflow push~~: done. GitHub Actions runs the Python checks (all extras, CPU torch)
  and the web checks on every push and PR.
