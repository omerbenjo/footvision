# annotation/ (Phase 1)

Labeling tools. Ball positions use the TrackNet CSV format `Frame,Visibility,X,Y`
(Visibility 1 = visible, 0 = not visible). Workflow: pre-annotate with the current model
(`footvision run --stage ball` → `ball.parquet` → CSV), then manually correct hard examples
(CVAT / Label Studio or the upstream OpenCV review tool in
`vendor/beach_volley_vision/scripts/annotate_ball.py`; note that its CSVs use 2 = not visible and
0 = unlabeled, see DECISIONS.md ADR-0014).

First targets (spec): 5,000 ball frames from ≥ 6 videos; touches (frame, player, body part,
type) later.
