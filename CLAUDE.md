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

# infra / API
cp .env.example .env && docker compose up -d
uv run alembic upgrade head
uv run footvision serve              # GET http://127.0.0.1:8010/health
```

## Layout

`footvision/pipeline/dag.py` (DAG + cache), `footvision/stages/*` (one module per stage),
`footvision/court.py` (geometry), `footvision/evaluation/*` (metrics + harness),
`footvision/api/*` (FastAPI, SQLAlchemy models, Alembic), `configs/`, `eval/`, `training/`,
`annotation/`, `vendor/`. Outputs: `outputs/<video_id>/<stage>/` (gitignored).
