# eval/

* `manifest.yaml` — the fixed test set (never used for training).
* `annotations/` — committed ground truth for test videos (small CSV/JSON files only).
* `results/` — `<pipeline_version>.json` written by `footvision eval ...` (gitignored).

Metrics and MVP targets (spec): ball F1 ≥ 0.85 (10 px @1080p); rally boundary IoU ≥ 0.85;
touch F1 ≥ 0.80 (±3 frames); attribution accuracy ≥ 0.85; body part accuracy ≥ 0.75;
ID switches per rally ≤ 0.2; court mapping error ≤ 30 cm; processing ≤ 1.5 GPU-min per match-min.

## Annotation formats (`eval/annotations/`)

| manifest field | CSV columns | used by |
|---|---|---|
| `ball` | `Frame,Visibility,X,Y` (TrackNet) | `footvision eval ball` |
| `rallies` | `rally_id,start_frame,end_frame` | `eval rally` (mean IoU), `eval players` (rally spans) |
| `touches` | `frame,player,body_part,type` | `eval touches` (F1 ±3 frames, attribution, body part, type) |
| `players` | `frame,player_id,x1,y1,x2,y2` (ids fixed per person) | `eval players` (ID switches per rally) |
| `court_points` | `frame,x_px,y_px,x_m,y_m` (known marks on the sand) | `eval players` (court mapping error) |

Predictions are read from `outputs/<video_id>/` (located through `video`) or from an explicit
`run_dir`. The predicted player id used for ID switches is the slot (`A1..B2`): a slot swap
between two partners counts as a switch, because it corrupts their stats.
