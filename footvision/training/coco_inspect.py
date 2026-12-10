"""Inspect a Roboflow COCO export before using it (classes, originals, sequences, leakage).

Roboflow layout: `<dir>/{train,valid,test}/_annotations.coco.json` + images. File names look
like `<original-stem>_jpg.rf.<hash>.jpg`. File names alone are not enough:

* augmented copies share the stem but get their own image (exposure, grayscale) and boxes
  that differ by rounding, so copies are grouped by stem + boxes within a tolerance + thumbnail
  correlation;
* different videos are often exported as `frame0001...`, so the same stem can be several
  unrelated originals.

The summary answers what decides how a third-party dataset can be used: boxes per class and
their size, how many distinct originals there are, runs of consecutive frames (TrackNet trains
on sequences, single images are no use to it), and held-out originals that have a
near-identical twin in train (inflates reported validation scores).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from footvision.config import TrainingConfig

ANNOTATIONS = "_annotations.coco.json"
RF_SUFFIX = re.compile(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+$", re.IGNORECASE)
FRAME_NO = re.compile(r"^(.*?)[_\-. ]*(\d+)$")
TRAIN = "train"

Box = tuple[float, float, float, float]  # x, y, w, h in image pixels
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CocoImage:
    split: str
    path: Path
    stem: str
    width: int
    height: int
    boxes: tuple[Box, ...]
    classes: tuple[str, ...]
    # keypoint visibility flags per box (COCO: 0 unlabeled, 1 occluded, 2 visible), if any
    keypoints: tuple[tuple[int, ...], ...] = ()


def original_stem(file_name: str) -> str:
    return RF_SUFFIX.sub("", Path(file_name).stem)


def source_and_frame(stem: str) -> tuple[str, int | None]:
    m = FRAME_NO.match(stem)
    return (m.group(1), int(m.group(2))) if m else (stem, None)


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


def load_export(root: Path) -> list[CocoImage]:
    splits = sorted(p.parent for p in root.glob(f"*/{ANNOTATIONS}"))
    if (root / ANNOTATIONS).is_file():
        splits.append(root)
    if not splits:
        raise FileNotFoundError(f"no {ANNOTATIONS} under {root} (export as COCO JSON)")
    out: list[CocoImage] = []
    for split in splits:
        data = json.loads((split / ANNOTATIONS).read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in data["categories"]}
        anns: dict[int, list[tuple[Box, str, tuple[int, ...]]]] = defaultdict(list)
        for a in data["annotations"]:
            x, y, w, h = (float(v) for v in a["bbox"])
            vis = tuple(int(v) for v in a.get("keypoints", [])[2::3])
            anns[a["image_id"]].append(((x, y, w, h), cats[a["category_id"]], vis))
        for im in data["images"]:
            pairs = sorted(anns[im["id"]])
            out.append(
                CocoImage(
                    split=split.name,
                    path=split / im["file_name"],
                    stem=original_stem(im["file_name"]),
                    width=int(im["width"]),
                    height=int(im["height"]),
                    boxes=tuple(b for b, _, _ in pairs),
                    classes=tuple(c for _, c, _ in pairs),
                    keypoints=tuple(k for _, _, k in pairs) if any(k for *_, k in pairs) else (),
                )
            )
    return out


def keypoint_names(root: Path) -> list[str]:
    """Keypoint names of the first category that has them (COCO keypoint exports)."""
    for path in sorted(root.glob(f"*/{ANNOTATIONS}")) + sorted(root.glob(ANNOTATIONS)):
        for c in json.loads(path.read_text(encoding="utf-8"))["categories"]:
            if c.get("keypoints"):
                return [str(k) for k in c["keypoints"]]
    return []


def keypoint_summary(images: list[CocoImage], reps: list[int], names: list[str]) -> dict[str, Any]:
    """Per keypoint: originals where it is labelled visible / occluded; labelled points per box."""
    visible: Counter[int] = Counter()
    occluded: Counter[int] = Counter()
    per_box: Counter[int] = Counter()
    for i in reps:
        for flags in images[i].keypoints:
            per_box[sum(f > 0 for f in flags)] += 1
            for k, f in enumerate(flags):
                if f == 2:
                    visible[k] += 1
                elif f == 1:
                    occluded[k] += 1
    label = names or [str(k) for k in range(max(visible | occluded, default=-1) + 1)]
    return {
        "per_keypoint": {
            n: {"visible": visible[k], "occluded": occluded[k]} for k, n in enumerate(label)
        },
        "labelled_points_per_instance": dict(sorted(per_box.items())),
    }


def thumbnail(path: Path, size: int) -> FloatArray:
    """Grayscale thumbnail, zero mean and unit variance: copies differ only in exposure."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    v = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
    return np.asarray((v - v.mean()) / (v.std() + 1e-6), dtype=np.float64)


def correlation(a: FloatArray, b: FloatArray) -> float:
    return float(a @ b) / len(a)


def boxes_match(a: tuple[Box, ...], b: tuple[Box, ...], tol_px: float) -> bool:
    return len(a) == len(b) and all(
        max(abs(p - q) for p, q in zip(x, y, strict=True)) <= tol_px
        for x, y in zip(a, b, strict=True)
    )


def mirrored(im: CocoImage) -> tuple[Box, ...]:
    """Boxes of the horizontally flipped image (Roboflow's flip augmentation)."""
    return tuple(sorted((im.width - x - w, y, w, h) for x, y, w, h in im.boxes))


def flipped(thumb: FloatArray) -> FloatArray:
    side = round(float(np.sqrt(len(thumb))))
    return np.asarray(thumb.reshape(side, side)[:, ::-1].ravel(), dtype=np.float64)


def is_copy(
    a: CocoImage, b: CocoImage, ta: FloatArray, tb: FloatArray, cfg: TrainingConfig
) -> bool:
    """Same original: equal boxes and correlated pixels, as is or horizontally flipped."""
    tol, corr = cfg.coco_copy_box_tol_px, cfg.coco_copy_min_corr
    if boxes_match(a.boxes, b.boxes, tol) and correlation(ta, tb) >= corr:
        return True
    return boxes_match(a.boxes, mirrored(b), tol) and correlation(ta, flipped(tb)) >= corr


class _Union:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def group_copies(
    images: list[CocoImage], thumbs: list[FloatArray], cfg: TrainingConfig
) -> list[list[int]]:
    """Indices of each original's copies (same stem, matching boxes, correlated pixels;
    horizontal flips included)."""
    u = _Union(len(images))
    by_stem: dict[str, list[int]] = defaultdict(list)
    for i, im in enumerate(images):
        by_stem[im.stem].append(i)
    for idx in by_stem.values():
        for k, a in enumerate(idx):
            for b in idx[k + 1 :]:
                if is_copy(images[a], images[b], thumbs[a], thumbs[b], cfg):
                    u.join(a, b)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(images)):
        groups[u.find(i)].append(i)
    return sorted(groups.values())


def twin_pairs(
    images: list[CocoImage], reps: list[int], thumbs: list[FloatArray], cfg: TrainingConfig
) -> list[tuple[int, int]]:
    """(held-out original, train original) pairs that are near-identical video frames."""
    train = [i for i in reps if images[i].split == TRAIN]
    if not train:
        return []
    mat = np.stack([thumbs[i] for i in train])
    pairs: list[tuple[int, int]] = []
    for i in reps:
        if images[i].split == TRAIN:
            continue
        corr = mat @ thumbs[i] / len(thumbs[i])
        pairs.extend(
            (i, j)
            for k, j in enumerate(train)
            if corr[k] >= cfg.coco_twin_min_corr
            and boxes_match(images[i].boxes, images[j].boxes, cfg.coco_twin_box_tol_px)
        )
    return pairs


def train_twins(
    images: list[CocoImage], reps: list[int], thumbs: list[FloatArray], cfg: TrainingConfig
) -> dict[str, int]:
    """Held-out originals with a near-identical train original (neighbouring video frames)."""
    held = {i for i, _ in twin_pairs(images, reps, thumbs, cfg)}
    return dict(Counter(images[i].split for i in held))


def sequence_chains(
    images: list[CocoImage], reps: list[int], thumbs: list[FloatArray], cfg: TrainingConfig
) -> list[int]:
    """Lengths of chains of originals with consecutive frame numbers that also look alike.

    Name collisions (several videos as `frame0001...`) would fake runs, so a step from frame n
    to n+1 counts only when the two thumbnails correlate above `coco_seq_min_corr`.
    """
    by_key: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i in reps:
        src, frame = source_and_frame(images[i].stem)
        if frame is not None:
            by_key[(src, frame)].append(i)
    longest: dict[int, int] = {}
    has_next: set[int] = set()
    for (src, frame), idx in sorted(by_key.items(), key=lambda kv: kv[0][1]):
        prev = by_key.get((src, frame - 1), [])
        for i in idx:
            links = [p for p in prev if correlation(thumbs[p], thumbs[i]) >= cfg.coco_seq_min_corr]
            longest[i] = 1 + max((longest[p] for p in links), default=0)
            has_next.update(links)
    return [n for i, n in longest.items() if i not in has_next]


def inspect(root: Path, cfg: TrainingConfig, seq_len: int = 8) -> dict[str, Any]:
    images = load_export(root)
    thumbs = [thumbnail(im.path, cfg.coco_thumb_px) for im in images]
    groups = group_copies(images, thumbs, cfg)
    reps = [g[0] for g in groups]

    per_class: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"boxes": 0, "originals": 0, "size_px": []}
    )
    for i in reps:
        im = images[i]
        for box, name in zip(im.boxes, im.classes, strict=True):
            c = per_class[name]
            c["boxes"] += 1
            c["size_px"].append(float(np.sqrt(max(box[2], 0.0) * max(box[3], 0.0))))
        for name in set(im.classes):
            per_class[name]["originals"] += 1

    splits: dict[str, dict[str, Any]] = {}
    for split in sorted({im.split for im in images}):
        members = [i for i, im in enumerate(images) if im.split == split]
        originals = [i for i in reps if images[i].split == split]
        sizes = Counter(f"{images[i].width}x{images[i].height}" for i in members)
        splits[split] = {
            "images": len(members),
            "originals": len(originals),
            "originals_without_boxes": sum(not images[i].boxes for i in originals),
            "boxes_in_originals": sum(len(images[i].boxes) for i in originals),
            "image_sizes": dict(sizes.most_common(5)),
        }
    stems = Counter(images[i].stem for i in reps)
    chains = sequence_chains(images, reps, thumbs, cfg)
    split_sets = Counter(tuple(sorted({images[i].split for i in g})) for g in groups)
    return {
        "splits": splits,
        "classes": {
            k: {"boxes": v["boxes"], "originals": v["originals"], "size_px": _pct(v["size_px"])}
            for k, v in sorted(per_class.items())
        },
        "images": len(images),
        "originals": len(groups),
        "augmented_copies": len(images) - len(groups),
        "copies_per_original": dict(sorted(Counter(len(g) for g in groups).items())),
        "originals_in_several_splits": sum(n for k, n in split_sets.items() if len(k) > 1),
        "stems_shared_by_several_originals": sum(n > 1 for n in stems.values()),
        "name_patterns": dict(
            Counter(re.sub(r"\d+", "#", images[i].stem) for i in reps).most_common(10)
        ),
        "sequences": {
            "longest_run": max(chains, default=0),
            f"runs_ge_{seq_len}": sum(n >= seq_len for n in chains),
            f"frames_in_runs_ge_{seq_len}": sum(n for n in chains if n >= seq_len),
        },
        "held_out_with_train_twin": train_twins(images, reps, thumbs, cfg),
        **(
            {"keypoints": keypoint_summary(images, reps, keypoint_names(root))}
            if any(images[i].keypoints for i in reps)
            else {}
        ),
    }
