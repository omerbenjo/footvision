# FootVision

Computer-vision analysis of **2v2 footvolley** matches filmed by one fixed camera behind the
baseline. It produces per-player and per-pair stats and concrete improvement insights.

Built on top of [beach-volley-vision](https://github.com/ddecks/beach-volley-vision) (MIT;
TrackNetV3 ball tracking, rally FSM), which is vendored as a pinned submodule. FootVision adds
footvolley-specific calibration, touch detection, pose, stats and insights.

* Spec: [`docs/SPEC.pdf`](docs/SPEC.pdf) (authoritative), [`docs/SPEC.md`](docs/SPEC.md) (text)
* Decisions and deviations: [`docs/DECISIONS.md`](docs/DECISIONS.md)
* Status per spec item and metric gate: [`docs/STATUS.md`](docs/STATUS.md)
* Status: **MVP code complete (Phases 0–4, backend, web app)**. Every stage is implemented
  and tested on synthetic data. The accuracy gates have not been measured yet: they need real
  footvolley footage and annotations (see `docs/STATUS.md`).

## Pipeline

```
probe ── court ── motion ──┬── ball ── bounces ──┬── rally ── candidates ── pose ── touches ── stats ── insights
                           └── players ──────────┘
```

Each stage writes Parquet/JSON to `outputs/<video_id>/<stage>/`. It is cached on a hash of
its inputs, its config section and its code (`footvision/pipeline/dag.py`), so changing an
insight rule re-runs only `stats` and `insights`.

| Stage | What it does | Output |
| --- | --- | --- |
| `probe` | Reads fps, resolution and duration. Flags video under 50 fps or under 1080p as low reliability (warns, does not reject). | `probe.json` |
| `court` | Turns 4 corners, 2 net tops and the court size (8/8.5/9 m) into a homography H, a camera pose and a net check (≤ 30 cm). | `calibration.json` |
| `motion` | Detects camera motion (ORB outside the court) and compensates with an affine. Reports the frame to re-calibrate from. | `motion.json` |
| `ball` | TrackNetV3 plus a gravity-Kalman outlier filter. | `ball.parquet` |
| `players` | RF-DETR (Apache-2.0) and ByteTrack. Keeps 4 players inside the court polygon, assigns slots A1/A2/B1/B2, smooths with One-Euro, outputs feet in court metres, preview crops, and bystanders for blurring. | `players.parquet`, `others.parquet` |
| `bounces` | Bounce detection: vertical-velocity sign flip and speed drop, mapped at ball height. | `ball.parquet` (+`is_bounce`) |
| `rally` | FSM IDLE → SERVE_READY → IN_PLAY → DEAD with end reason ball_in / ball_out / net / lost. | `rallies.json` |
| `candidates` | Touch candidates from trajectory turns, speed ratio and occlusion gaps near players. | `candidates.parquet` |
| `pose` | RTMPose (rtmlib/ONNX), only within ±10 frames of candidates. | `pose.parquet` |
| `touches` | Keypoint verification, attribution via a Viterbi over the rules, body part, touch type, shark attack and outcome. | `match_events.json` |
| `stats` | Per player and pair: distance, heatmaps, body parts, serve/reception/attack outcomes, landings. Applies names and corrections. | `stats.json` |
| `insights` | 5 rules, picks the 3–5 strongest, words them (Claude with a numbers check, or templates), cuts blurred clips. | `report.json`, `report.html`, `clips/` |

## Setup (from a clean clone)

Prerequisites: [uv](https://docs.astral.sh/uv/), `git`, `ffmpeg`/`ffprobe` on PATH. Node 20+
is needed for the web app. Docker is needed for the local backend infra.

```bash
git clone --recurse-submodules git@github.com:<owner>/footvision.git
cd footvision                         # (or: git submodule update --init --recursive)

uv sync                               # core: torch, opencv, pandas, pyarrow, typer, ...
uv sync --all-extras                  # + [players] RF-DETR, [pose] rtmlib, [api] backend, [llm] Claude
uv run footvision --help

uv run footvision weights pull        # TrackNet + RF-DETR + RTMPose -> weights/ + manifest.json (sha256)
uv run footvision weights verify
```

uv installs Python 3.11 automatically if needed (`.python-version`).

## Running on a video (CLI)

Put videos in `data/raw/` (gitignored; see [`data/README.md`](data/README.md)).

```bash
# 1. Court calibration (once per video). Opens an OpenCV window:
#    click near-left, near-right, far-right, far-left corners, then the left and right top ends
#    of the net; 1/2/3 selects 8 / 8.5 / 9 m; Enter previews the court lines + net check.
uv run footvision court calibrate --video data/raw/match.mp4
#    ...or non-interactively with pixel coordinates:
uv run footvision court calibrate --video data/raw/match.mp4 \
    --corners "412,980;1508,982;1240,402;680,400" --net "560,300;1360,302" --size 8.5

# 2. Run the pipeline (opens the click tool if clicks are missing).
uv run footvision run --video data/raw/match.mp4 --court-config configs/court/frishman.yaml

#    Partial re-runs:
uv run footvision run --video data/raw/match.mp4 --from ball   # ball + everything downstream
uv run footvision run --video data/raw/match.mp4 --only rally  # just rally, cached inputs
uv run footvision run --video data/raw/match.mp4 --force       # ignore the cache

# 3. Names (optional): outputs/<video_id>/manual/players.json
#    {"A1": {"name": "Dana", "slot": "A1"}, ...}  -> re-runs only stats + insights

# 4. Results
open outputs/<video_id>/insights/report.html
uv run footvision render --video data/raw/match.mp4 --start 30 --end 90   # debug overlay
```

Options: `--device auto|cpu|mps|cuda`, `--batch-size N`. `run.json` records the stage timings
and the `pipeline_version`, which is a hash of the config, the weights manifest and the
package version.

**Insight wording with Claude (optional):** `uv sync --extra llm`, then
`ant auth login   # or set ANTHROPIC_API_KEY`. The model sees only slot labels (A1..B2) and
numbers, never names, images or video. Names are filled in locally. A sentence containing a
number that is not in the facts is discarded and its template is used instead. Without
credentials, templates are used. Set `insights.use_llm: false` to never call the API.

## Evaluation

The fixed test set is listed in [`eval/manifest.yaml`](eval/manifest.yaml) and is **never
used for training**. Annotation formats are in [`eval/README.md`](eval/README.md).

```bash
uv run footvision eval ball       # TrackNet P/R/F1 at 10 px @1080p          (target F1 >= 0.85)
uv run footvision eval rally      # mean IoU of rally boundaries             (>= 0.85)
uv run footvision eval touches    # F1 ±3 frames, attribution, body part     (>= 0.80 / 0.85 / 0.75)
uv run footvision eval players    # ID switches per rally, court error       (<= 0.2 / <= 30 cm)
```

Results go to `eval/results/<pipeline_version>.json`.

## Training (Phase 1)

See [`training/README.md`](training/README.md):

* `footvision train hard-examples` mines clips with pre-filled CSVs.
* `footvision train dataset` builds the TrackNet layout and refuses any test-set video, by
  path or by content.
* `footvision train finetune` runs the upstream WBCE fine-tune on a GPU machine.

## Product backend

The spec's architecture is a light API plus a GPU worker fed from a queue.

* **FastAPI** handles matches, consent, presigned multipart uploads, calibration, player
  assignment, status, events, corrections, report and history.
* **Redis + RQ** queues the jobs (preview, process, refresh), with retries.
* **S3 / MinIO** stores videos, reports and clips. **Postgres** stores the data.

Details: ADR-0028 in `docs/DECISIONS.md`.

```bash
cp .env.example .env                  # then change the passwords
docker compose up -d
uv run alembic upgrade head           # 0001 + 0002 (users, consents, processing state)
uv run footvision api create-user --email me@example.com --role admin   # prints a token once
uv run footvision serve               # API on http://127.0.0.1:8010 (GET /health)
uv run footvision worker              # on the GPU machine
uv run footvision api purge-videos    # daily: delete source videos past retention (30 days)
```

Privacy (spec):
* All 4 players consent on the upload screen. A minor needs a parent's consent. Training
  use is a separate consent.
* Bystanders outside the court are blurred in clips.
* Source videos are deleted after the retention period. `DELETE /matches/{id}` erases a
  match.
* Each user sees only their own matches, or their players' matches if they are a coach.
* Presigned URLs expire after 15 minutes.

## Web app

React + Vite, Hebrew RTL. It covers upload with consent, court clicks with an overlay to
approve, player assignment from crops, progress per stage, event review and correction, and
the report.

```bash
cd web && npm install && npm run dev  # http://localhost:5173, proxies /api -> :8010
```

See [`web/README.md`](web/README.md). The bucket CORS must allow `PUT` and expose `ETag`.

## Development

```bash
uv run ruff check && uv run ruff format --check && uv run mypy footvision && uv run pytest
cd web && npm run typecheck && npm test
uv run pre-commit install             # ruff, large-file / secret / media guards
```

Tests that need the downloaded weights are marked `@pytest.mark.weights` and are skipped when
the weights are absent. CI runs `pytest -m "not weights and not video"` on CPU. The API tests
use SQLite with fake storage and a fake queue, so they don't need Docker. See
[`CLAUDE.md`](CLAUDE.md) for the working rules.

## Repository layout

```
configs/            pipeline.yaml (all thresholds), court/<venue>.yaml
footvision/
  pipeline/         dag.py (DAG + cache + progress), version.py (pipeline_version)
  stages/           one module per stage (probe ... insights)
  events/           bounces, rally FSM, touch candidates, touch decoding (Viterbi)
  players/          detection (RF-DETR), tracking (ByteTrack + slots), pose (RTMPose)
  analytics/        stats, insights/ (5 rules), wording (LLM + numbers check), clips, report
  evaluation/       ball + event metrics, harness, targets
  training/         pre-annotation, hard examples, dataset builder, fine-tune launcher, guard
  api/              FastAPI routes, auth, storage, jobs, worker, retention, models, migrations
  naming.py, corrections.py   manual inputs (names, touch corrections)
  court.py, court_tool.py, render.py
web/                React app
training/ annotation/ eval/   docs + specs for those workflows
vendor/             beach_volley_vision (pinned submodule, never edited)
tests/              unit + end-to-end tests on synthetic data
data/, weights/, outputs/, work/   gitignored
```

## Troubleshooting

* **`ModuleNotFoundError: footvision` on macOS with an iCloud-synced Desktop/Documents.**
  iCloud marks files inside `.venv` as hidden and Python skips hidden `.pth` files. Keep the venv
  out of iCloud: `rm -rf .venv && mkdir .venv.nosync && ln -s .venv.nosync .venv && uv sync --all-extras`.
* **Port already in use** on `docker compose up`: change `POSTGRES_PORT`/`REDIS_PORT`/`MINIO_PORT`
  in `.env` (and the matching URLs).
* **Upload fails with "no ETag"**: expose the `ETag` header in the bucket CORS settings.
