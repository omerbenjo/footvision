# FootVision — instructions for Claude sessions

Computer-vision analysis of 2v2 footvolley matches (fixed camera behind the baseline).
Spec: `docs/SPEC.pdf` (authoritative) / `docs/SPEC.md` (extraction). Decisions and deviations:
`docs/DECISIONS.md`. Read both before changing behaviour.

## Working rules

- **Investigate first.** Inspect the code/env before writing; send a short plan with findings
  and wait for an OK before building anything non-trivial.
- **Never `git commit` or `git push` without explicit approval.** When a chunk is ready: run the
  checks, show the full output, propose a short targeted commit message
  (e.g. `scaffold: add stage interface and DAG cache`), and wait.
- Before every proposed commit run all four and report full results, not a summary:
  `uv run ruff check`, `uv run ruff format --check`, `uv run mypy footvision`, `uv run pytest`.
- Fix root causes, not symptoms. Never silence a failing test or a type error to get green.
- Never commit `.env`, secrets, videos, model weights or annotation data. Check `git status`
  before proposing any commit.
- Ask before installing anything system-level (brew/apt, CUDA, drivers). Python packages inside
  the project env (`uv add`) are fine.
- Blocked step (auth, GPU, license)? Stop that step, say exactly what's needed, continue with the rest.
- Record every decision / deviation from the spec in `docs/DECISIONS.md`.
- `vendor/beach_volley_vision` is a pinned submodule: **never edit it**. Adapt in
  `footvision/stages/` wrappers; load upstream files via `footvision/vendor.py`.
- No Ultralytics / AGPL code or weights. Permissive licenses only (MIT / Apache-2.0).
- Every algorithm threshold lives in `configs/pipeline.yaml`, not in code.
- The eval test set (`eval/manifest.yaml`) is never used for training.
- A stage whose logic changes outside its own module (helpers, vendored code) needs its
  `code_version` bumped; edits to the stage's own file invalidate the cache automatically.

## Commands

```bash
# setup
git submodule update --init --recursive
uv sync --all-extras                 # or: uv sync --extra api   (no RF-DETR / RTMPose)
uv run footvision weights pull       # weights/ + weights/manifest.json (sha256 checked at load)
# + weights/players_ft/rfdetr-medium-players.pth (fine-tuned, not pulled; ADR-0030)

# run
uv run footvision court calibrate --video data/raw/x.mp4          # click tool (or --corners/--net)
uv run footvision run --video data/raw/x.mp4 [--court-config configs/court/frishman.yaml]
uv run footvision run --video data/raw/x.mp4 --from ball          # re-run ball + downstream
uv run footvision run --video data/raw/x.mp4 --only rally         # one stage on cached inputs
uv run footvision render --video data/raw/x.mp4 [--start 10 --end 70]

# test / eval
uv run ruff check && uv run ruff format --check && uv run mypy footvision && uv run pytest
uv run pytest -m "not weights and not video"                      # what CI runs
uv run footvision eval ball [--manifest eval/manifest.yaml]

uv run footvision eval rally|touches|players
uv run footvision eval coco-ball --dir data/roboflow/<name>     # zero-shot ball baseline on a COCO export
uv run footvision eval coco-players --dir data/roboflow/<name>  # person recall per labelled player class

# training (Phase 1; every step runs the test-set guard)
uv run footvision train hard-examples --video data/raw/x.mp4 --out-dir data/hard_examples/x
uv run footvision train dataset --spec training/sets/<name>.yaml
uv run footvision train finetune --dry-run
uv run footvision train inspect-coco --dir data/roboflow/<name>   # third-party COCO export
uv run footvision train detector --dir data/roboflow/<name> [--limit 40 --epochs 1]  # RF-DETR one-class fine-tune (`train` extra)
uv run footvision train court-set                                # court keypoints set + zip for Colab (ADR-0033)

# TV broadcasts (`broadcast` extra): points from the scoreboard, replays skipped (ADR-0032)
uv run footvision broadcast points --video data/raw/x.mp4 --broadcast configs/broadcast/<name>.yaml \
    [--teams "A|B" --template data/annotations/x.csv]
uv run footvision broadcast shots --video data/raw/x.mp4 --labels data/annotations/x_shots.txt  # rally windows from main-camera shots (ADR-0036)
uv run footvision broadcast detect --video data/raw/x.mp4 --broadcast configs/broadcast/<name>.yaml   # players + ball (ADR-0037)
uv run footvision broadcast pano --video data/raw/x.mp4 --broadcast configs/broadcast/<name>.yaml     # frames -> panorama (ADR-0038)
uv run footvision broadcast court --video data/raw/x.mp4 --corners "x,y;x,y;x,y;x,y"   # corners on pano/mean.jpg
uv run footvision broadcast attacks --video data/raw/x.mp4 --broadcast configs/broadcast/<name>.yaml  # tags_auto.json (ADR-0039)
cd web && npm run dev    # then http://localhost:5173/#/local: points on video + review (dev only, no API)

# infra / API / worker
cp .env.example .env && docker compose up -d
uv run alembic upgrade head
uv run footvision api create-user --email me@x --role admin
uv run footvision serve              # GET http://127.0.0.1:8010/health
uv run footvision worker             # RQ jobs: preview / process / refresh
uv run footvision api purge-videos   # retention (daily)

# web app
cd web && npm install && npm run dev && npm test && npm run typecheck
```

## Layout

`footvision/pipeline/dag.py` (DAG + cache), `footvision/stages/*` (one module per stage),
`footvision/events/*` (bounces, rally FSM, candidates, touches), `footvision/players/*`,
`footvision/analytics/*` (stats, insight rules, wording, clips, report),
`footvision/evaluation/*` (metrics + harness), `footvision/training/*` (Phase 1 tooling),
`footvision/api/*` (FastAPI routes, auth, storage, jobs, worker, models, Alembic), `web/`
(React app), `configs/`, `eval/`, `training/`, `annotation/`, `vendor/`.
Outputs: `outputs/<video_id>/<stage>/`; manual inputs in `outputs/<video_id>/manual/`
(court clicks, names, touch corrections). All gitignored. Status per spec item: `docs/STATUS.md`.
