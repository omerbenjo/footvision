# FootVision

Computer-vision analysis of **2v2 footvolley** matches filmed by one fixed camera behind the
baseline. It produces per-player and per-pair stats and concrete improvement insights.

Built on top of [beach-volley-vision](https://github.com/ddecks/beach-volley-vision) (MIT;
TrackNetV3 ball tracking, rally FSM), which is vendored as a pinned submodule. FootVision adds
footvolley-specific calibration, touch detection, pose, stats and insights.

* Spec: [`docs/SPEC.pdf`](docs/SPEC.pdf) (authoritative), [`docs/SPEC.md`](docs/SPEC.md) (text)
* Decisions and deviations: [`docs/DECISIONS.md`](docs/DECISIONS.md)
* Status: **Phase 0**. Infrastructure, `probe → court → ball → rally`, render, eval harness
  and API skeleton work. `players`, `pose`, `touches`, `stats` and `insights` are stubs with
  interfaces.

## Pipeline

```
probe ──┬── court ── players ── pose ──┐
        └── ball ──┬───────────────────┼── touches ── stats ── insights
                   └── rally ──────────┘
```

Each stage writes Parquet/JSON to `outputs/<video_id>/<stage>/` and is cached on
hash(inputs + its config section + its code). See `footvision/pipeline/dag.py`.

| Stage | Phase 0 | Output |
| --- | --- | --- |
| `probe` | ffprobe fps / resolution / duration; flags < 50 fps or < 1080p (warns, doesn't reject) | `probe.json` |
| `court` | 4 corners + 2 net tops + size (8/8.5/9 m) → homography H, camera pose, net check | `calibration.json` |
| `ball` | TrackNetV3 (upstream weights) + gravity-Kalman outlier rejection | `ball.parquet` |
| `rally` | upstream ball-visibility FSM (SERVE_READY comes in Phase 2) | `rallies.json` |
| `players`, `pose`, `touches`, `stats`, `insights` | stubs | — |

## Setup (from a clean clone)

Prerequisites: [uv](https://docs.astral.sh/uv/), `git`, `ffmpeg`/`ffprobe` on PATH.
Docker is only needed for the local backend infra.

```bash
git clone --recurse-submodules git@github.com:<owner>/footvision.git
cd footvision                         # (or: git submodule update --init --recursive)

uv sync                               # core: torch, opencv, pandas, pyarrow, typer, ...
uv sync --all-extras                  # + [players] RF-DETR, [pose] rtmlib, [api] FastAPI stack
uv run footvision --help

uv run footvision weights pull        # ~136 MB from HuggingFace -> weights/ + manifest.json
uv run footvision weights verify
```

uv installs Python 3.11 automatically if needed (`.python-version`).

## Running on a video

Put videos in `data/raw/` (gitignored; see [`data/README.md`](data/README.md)).

```bash
# 1. Court calibration (once per video). Opens an OpenCV window:
#    click near-left, near-right, far-right, far-left corners, then the left and right top ends
#    of the net; 1/2/3 selects 8 / 8.5 / 9 m; Enter previews the court lines + net check.
uv run footvision court calibrate --video data/raw/match.mp4
#    ...or non-interactively with pixel coordinates:
uv run footvision court calibrate --video data/raw/match.mp4 \
    --corners "412,980;1508,982;1240,402;680,400" --net "560,300;1360,302" --size 8.5

# 2. Run the pipeline (all implemented stages; opens the click tool if clicks are missing).
uv run footvision run --video data/raw/match.mp4 --court-config configs/court/frishman.yaml

#    Partial re-runs:
uv run footvision run --video data/raw/match.mp4 --from ball   # ball + everything downstream
uv run footvision run --video data/raw/match.mp4 --only rally  # just rally, cached inputs
uv run footvision run --video data/raw/match.mp4 --force       # ignore the cache

# 3. Overlay for visual inspection (ball trail, court lines, frame number, rally state).
uv run footvision render --video data/raw/match.mp4 --start 30 --end 90
```

Options: `--device auto|cpu|mps|cuda`, `--batch-size N`. Outputs land in
`outputs/<video_id>/`, and `run.json` records stage timings and the `pipeline_version`.

`footvision version` prints the `pipeline_version` = hash(config + weights manifest + package
version). It is stored with every run and eval result.

## Evaluation

The fixed test set is listed in [`eval/manifest.yaml`](eval/manifest.yaml) and is **never used
for training**. Annotations use the TrackNet CSV format (`Frame,Visibility,X,Y`).

```bash
uv run footvision eval ball                                        # test set
uv run footvision eval ball --manifest tests/fixtures/eval/manifest.yaml   # fixture demo
```

A prediction counts as correct within 10 px at 1080p, scaled for other resolutions. Results go
to `eval/results/<pipeline_version>.json`. `eval rally|touches|players` print their metric
definitions; they are implemented in later phases.

## Local backend (Postgres 16, Redis 7, MinIO)

```bash
cp .env.example .env                  # then change the passwords
docker compose up -d
uv run alembic upgrade head           # matches, players, match_players, rallies, touches, insights, corrections
uv run footvision serve               # http://127.0.0.1:8010/health
curl -s localhost:8010/health
```

## Development

```bash
uv run ruff check && uv run ruff format --check && uv run mypy footvision && uv run pytest
uv run pre-commit install             # ruff, large-file / secret / media guards
```

Tests that need the downloaded weights are marked `@pytest.mark.weights` and skipped when the
weights are absent; CI runs `pytest -m "not weights and not video"` on CPU.
See [`CLAUDE.md`](CLAUDE.md) for the working rules.

## Repository layout

```
configs/            pipeline.yaml (all thresholds), court/<venue>.yaml
footvision/
  pipeline/         dag.py (DAG + cache), version.py (pipeline_version)
  stages/           probe, court, ball, players, pose, rally, touches, stats, insights
  analytics/        stats.py, insights/ (Phase 4)
  evaluation/       ball metrics, harness, later-phase metric definitions
  api/              FastAPI app, settings, SQLAlchemy models, Alembic migrations
  court.py          homography, camera pose, net check
  court_tool.py     OpenCV click tool
  render.py         overlay MP4
training/           TrackNet fine-tune (Phase 1)
annotation/         pre-annotation + labeling tools (Phase 1)
eval/               manifest.yaml, annotations/, results/
vendor/             beach_volley_vision (pinned submodule, never edited)
tests/              unit tests + tiny fixtures
data/, weights/     gitignored (READMEs explain the layout)
```

## Troubleshooting

* **`ModuleNotFoundError: footvision` on macOS with an iCloud-synced Desktop/Documents.**
  iCloud marks files inside `.venv` as hidden and Python skips hidden `.pth` files. Keep the venv
  out of iCloud: `rm -rf .venv && mkdir .venv.nosync && ln -s .venv.nosync .venv && uv sync --all-extras`.
* **Port already in use** on `docker compose up`: change `POSTGRES_PORT`/`REDIS_PORT`/`MINIO_PORT`
  in `.env` (and the matching URLs).
