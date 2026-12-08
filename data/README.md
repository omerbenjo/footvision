# data/ (gitignored, never committed)

```
data/
  raw/            source videos as recorded (mp4/mov), one file per match or segment
                  + <name>.meta.json: date, location, player names, consent (spec "צילום")
  clips/          cut clips (e.g. 60 s baseline clips, rally clips)
  annotations/    working annotation files before they are promoted to eval/annotations/
  training/       extracted training data (frames / NPZ) for the Phase 1 fine-tune
```

Recording protocol (spec): phone on a tripod behind the baseline, centred, as high as the tripod
goes; 1080p at 60 fps with locked exposure; all 4 court corners and the net in frame for the
whole recording. Every player's consent is required, plus a parent's consent under 18.
Pipeline outputs go to `outputs/<video_id>/` (also gitignored).
