# Phase 0 baseline

Status: **throughput measured on synthetic video only**. The real-video baseline (Step 10 of
the kickoff) is waiting for footvolley recordings in `data/raw/`. Detection counts below come
from a synthetic test pattern and say nothing about accuracy; there are no annotations yet,
so no accuracy is claimed anywhere.

## Machine

Apple M4, 32 GB RAM, macOS 26.6, Python 3.11.18, torch 2.15 (MPS available, no CUDA).

## Ball stage throughput (upstream `tracknet_best.pt`, seq_len 8, batch 8)

Input: 60 s synthetic clip, 1920×1080 @ 60 fps, H.264 (`ffmpeg testsrc2`), 3,600 frames.

| Device | Median bg | Inference + post | Total `ball` | Throughput | Processing time per video minute |
| --- | --- | --- | --- | --- | --- |
| MPS | 20.9 s | 141.3 s | 162.2 s | 22.2 fps | 162 s (2.7 min/min) |
| CPU | 20.9 s | 612.1 s | 633.0 s | 5.7 fps | 633 s (10.5 min/min) |

`probe` 0.05 s, `court` < 0.01 s, `rally` 0.06 s.
Spec target: ≤ 1.5 GPU-minutes per match-minute on one GPU. The M4 GPU over MPS misses it by
about 1.8×. Expected levers (Phase 1): fp16 / channels-last on CUDA, overlapping decode with
inference, and a cheaper median-background estimate (currently 150 random seeks, ~21 s/min of
video here).

## Players stage throughput (RF-DETR medium, MPS)

Measured on synthetic frames: about 6 detections/s on the M4 over MPS. With the default
`players.det_every_frames: 2` at 60 fps that is about 30 detections per video second, so
about 5 minutes of processing per video minute on this machine. That is far from the
1.5 min/min target; a CUDA GPU is the intended hardware. If a GPU run still misses the
target, the levers are `det_every_frames: 4` (ByteTrack bridges the gaps), the RF-DETR
small/nano checkpoints, and batching decode with detection.

## To run when videos arrive

```bash
uv run footvision court calibrate --video data/raw/<v>.mp4   # owner does the clicks
uv run footvision run --video data/raw/<v>.mp4
uv run footvision render --video data/raw/<v>.mp4
cat outputs/<video_id>/ball/summary.json                     # frames, visible, outliers, timing
```

Report per video: fps and resolution (`probe.json`), processing time per minute of video, frames
with ball detected vs not, and a few frame numbers where it clearly fails (check them in the
overlay). Also A/B the TrackNet input layout (median first vs last, ADR-0008) on the first
real clip.
