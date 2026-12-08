"""Inspect a Roboflow COCO export before using it (classes, sources, sequences, leakage).

Roboflow layout: `<dir>/{train,valid,test}/_annotations.coco.json` + images. File names look
like `<original-stem>_jpg.rf.<hash>.jpg`; augmented copies share the original stem.

Answers what decides how a third-party dataset can be used:
* boxes and images per class, box sizes in pixels (balls are tiny);
* how many source videos / frames, and runs of consecutive frames (TrackNet trains on
  sequences of `seq_len` frames, single images are no use to it);
* augmentation duplicates and the same source frame in several splits (leakage).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ANNOTATIONS = "_annotations.coco.json"
RF_SUFFIX = re.compile(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+$", re.IGNORECASE)
FRAME_NO = re.compile(r"^(.*?)[_\-. ]*(\d+)$")


def original_stem(file_name: str) -> str:
    return RF_SUFFIX.sub("", Path(file_name).stem)


def source_and_frame(stem: str) -> tuple[str, int | None]:
    m = FRAME_NO.match(stem)
    return (m.group(1) or stem, int(m.group(2))) if m else (stem, None)


def runs(frames: list[int]) -> list[int]:
    """Lengths of runs of consecutive frame numbers."""
    out: list[int] = []
    prev: int | None = None
    for f in sorted(set(frames)):
        if prev is not None and f == prev + 1:
            out[-1] += 1
        else:
            out.append(1)
        prev = f
    return out


def _pct(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    a = np.asarray(values, dtype=np.float64)
    quantiles = (("p10", 10), ("p50", 50), ("p90", 90))
    return {k: round(float(np.percentile(a, q)), 1) for k, q in quantiles}


def inspect(root: Path, seq_len: int = 8) -> dict[str, Any]:
    splits = sorted(p.parent for p in root.glob(f"*/{ANNOTATIONS}"))
    if (root / ANNOTATIONS).is_file():
        splits.append(root)
    if not splits:
        raise FileNotFoundError(f"no {ANNOTATIONS} under {root} (export as COCO JSON)")
    per_class: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"boxes": 0, "images": set(), "size_px": []}
    )
    split_info: dict[str, Any] = {}
    stems_by_split: dict[str, set[str]] = {}
    frames_by_source: dict[str, set[int]] = defaultdict(set)
    copies: Counter[str] = Counter()
    unlabeled = 0
    for split in splits:
        data = json.loads((split / ANNOTATIONS).read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in data["categories"]}
        images = {im["id"]: im for im in data["images"]}
        labeled: set[int] = set()
        for a in data["annotations"]:
            c = per_class[cats[a["category_id"]]]
            c["boxes"] += 1
            c["images"].add((split.name, a["image_id"]))
            w, h = a["bbox"][2], a["bbox"][3]
            c["size_px"].append(float(np.sqrt(max(w, 0) * max(h, 0))))
            labeled.add(a["image_id"])
        unlabeled += len(set(images) - labeled)
        stems: set[str] = set()
        for im in images.values():
            stem = original_stem(im["file_name"])
            stems.add(stem)
            copies[stem] += 1
            src, frame = source_and_frame(stem)
            if frame is not None:
                frames_by_source[src].add(frame)
        stems_by_split[split.name] = stems
        sizes = Counter((im["width"], im["height"]) for im in images.values())
        split_info[split.name] = {
            "images": len(images),
            "boxes": len(data["annotations"]),
            "image_sizes": {f"{w}x{h}": n for (w, h), n in sizes.most_common(5)},
        }
    names = list(stems_by_split)
    leaked = {
        f"{a}/{b}": len(stems_by_split[a] & stems_by_split[b])
        for i, a in enumerate(names)
        for b in names[i + 1 :]
        if stems_by_split[a] & stems_by_split[b]
    }
    run_lengths = [r for fr in frames_by_source.values() for r in runs(list(fr))]
    per_source = Counter({s: len(f) for s, f in frames_by_source.items()})
    return {
        "splits": split_info,
        "classes": {
            k: {"boxes": v["boxes"], "images": len(v["images"]), "size_px": _pct(v["size_px"])}
            for k, v in sorted(per_class.items())
        },
        "unlabeled_images": unlabeled,
        "unique_source_frames": len(copies),
        "augmented_copies": sum(n - 1 for n in copies.values()),
        "sources": len(frames_by_source),
        "frames_per_source": dict(per_source.most_common(20)),
        "sequences": {
            "longest_run": max(run_lengths, default=0),
            f"runs_ge_{seq_len}": sum(r >= seq_len for r in run_lengths),
            f"frames_in_runs_ge_{seq_len}": sum(r for r in run_lengths if r >= seq_len),
        },
        "leakage_between_splits": leaked,
    }
