# web/ — FootVision web app (React + Vite + TypeScript)

Hebrew, right-to-left UI for the spec's user flow: upload with the 4 consents, court
calibration (6 clicks plus overlay approval), player assignment from crops, processing
progress, event review and corrections, then the report (insights with clips, landing map,
player table, comparison with previous matches).

```bash
cd web
npm install
npm run dev          # http://localhost:5173, proxies /api -> http://127.0.0.1:8010 (footvision serve)
npm test             # vitest (upload slicing/retries, clicks, court geometry, validation)
npm run build        # typecheck + dist/
```

**Local results (no API, no sign-in):** `npm run dev`, then http://localhost:5173/#/local
lists every `outputs/<id>/broadcast/points.json`. A match page plays each point from the
local video (only files under `data/`) and saves your right/wrong marks to
`outputs/<id>/broadcast/review.json`. Downloads are often fragmented MP4, which Safari does not play when
streamed: make a browser copy once with `ffmpeg -i data/raw/x.mp4 -vf scale=1280:-2,fps=30
-c:v h264_videotoolbox -b:v 3500k -an -movflags +faststart
outputs/<id>/broadcast/video_web.mp4`; the viewer uses it when present. `web/localData.ts` serves this from the Vite dev
server only; a production build does not include it.

**Attack tagging:** under each point, pick the player who sent the ball, then the zone (or out,
net, free ball, shark attack). Tag every attack in the rally, in order, including attacks that
were dug and play went on. Tags are saved to `outputs/<id>/broadcast/tags.json`, and the
per-player summary on the same page is calculated from them.

* Sign in with an API token (`uv run footvision api create-user --email ... --role ...`).
* Uploads go straight from the browser to S3/MinIO with presigned multipart URLs. The
  bucket's CORS must allow `PUT` from the web origin and expose the `ETag` header.
* To serve the app from another origin, set `VITE_API_BASE` at build time and
  `CORS_ORIGINS` on the API.
