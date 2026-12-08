# weights/ (gitignored, never committed)

Populated by `uv run footvision weights pull`:

```
weights/
  manifest.json       file, source, pinned revision, sha256, size, license
  tracknet_best.pt    upstream beach-volley TrackNetV3 fine-tune (MIT)
                      hf://deadfast/beach-volley-vision-models @ b03107e
```

The pipeline refuses to load a file that is missing from `manifest.json` or whose sha256 does
not match. Phase 1 adds `tracknet_footvolley_v1.pt` (our fine-tune), which the spec config
points at.
