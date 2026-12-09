"""Court keypoint training set from the *court keypoints* v4 Roboflow export (ADR-0033).

The export marks 6 points on side-view footvolley footage: the 4 court corners and the base
of the 2 net posts. Roboflow stretched every 16:9 frame to 640x640, so the points are not
where they are in a real frame. This module undoes the stretch (resizes the image back to
16:9) and writes one plain JSON per split for the Colab notebook
`training/colab/train_court_keypoints.ipynb`.

Names: the export's "top" is the far sideline and "bot" the near one (the side the camera
stands on). They are renamed to far_/near_ so they read like `footvision.court`.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import cv2

# Export order: top-left-cornet, top-post, top-right-corner, bot-right-corner, bot-post,
# bot-left-corner.
KEYPOINTS = (
    "far_left_corner",
    "far_post",
    "far_right_corner",
    "near_right_corner",
    "near_post",
    "near_left_corner",
)
# A horizontal flip swaps left and right; the posts stay.
FLIP_INDEX = (2, 1, 0, 5, 4, 3)
SPLITS = ("train", "valid", "test")
FRAME_SIZE = (960, 540)  # width, height: 16:9
JPEG_QUALITY = 88  # the Colab zip is about 430 MB instead of 670


def _keypoints(raw: list[float], sx: float, sy: float, size: tuple[int, int]) -> list[list[float]]:
    """[[x, y, v]] * 6 in the 16:9 frame; a point outside the frame becomes unlabelled."""
    w, h = size
    out = []
    for i in range(len(KEYPOINTS)):
        x, y, v = raw[3 * i : 3 * i + 3]
        x, y = x * sx, y * sy
        if v <= 0 or not (0 <= x < w and 0 <= y < h):
            out.append([0.0, 0.0, 0])
        else:
            out.append([round(x, 2), round(y, 2), 2])
    return out


def convert_split(src: Path, dst: Path, size: tuple[int, int] = FRAME_SIZE) -> dict[str, Any]:
    """Convert one split; returns counts. Images without a labelled point are dropped."""
    coco = json.loads((src / "_annotations.coco.json").read_text())
    names = next(c["keypoints"] for c in coco["categories"] if "keypoints" in c)
    if len(names) != len(KEYPOINTS):
        raise ValueError(f"{src}: expected {len(KEYPOINTS)} keypoints, got {names}")
    best: dict[int, dict[str, Any]] = {}
    for a in coco["annotations"]:
        if a.get("num_keypoints", 0) > best.get(a["image_id"], {}).get("num_keypoints", 0):
            best[a["image_id"]] = a
    dst.mkdir(parents=True, exist_ok=True)
    w, h = size
    items, dropped = [], 0
    visible = [0] * len(KEYPOINTS)
    for img in coco["images"]:
        ann = best.get(img["id"])
        if ann is None:
            dropped += 1
            continue
        sx, sy = w / img["width"], h / img["height"]
        kps = _keypoints(ann["keypoints"], sx, sy, size)
        if not any(v for _, _, v in kps):
            dropped += 1
            continue
        im = cv2.imread(str(src / img["file_name"]))
        if im is None:
            raise ValueError(f"unreadable image {src / img['file_name']}")
        small = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst / img["file_name"]), small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        bx, by, bw, bh = ann["bbox"]
        box = [bx * sx, by * sy, min((bx + bw) * sx, w), min((by + bh) * sy, h)]
        items.append(
            {
                "file": img["file_name"],
                "source": img.get("extra", {}).get("name", img["file_name"]),
                "box": [round(c, 2) for c in box],
                "keypoints": kps,
            }
        )
        for i, (_, _, v) in enumerate(kps):
            visible[i] += bool(v)
    meta = {"keypoints": list(KEYPOINTS), "flip_index": list(FLIP_INDEX), "size": [w, h]}
    (dst / "annotations.json").write_text(json.dumps({**meta, "items": items}))
    return {
        "images": len(items),
        "dropped": dropped,
        "sources": len({i["source"] for i in items}),
        "visible": dict(zip(KEYPOINTS, visible, strict=True)),
    }


def build_court_set(src: Path, dst: Path, size: tuple[int, int] = FRAME_SIZE) -> dict[str, Any]:
    """Convert train/valid/test of the export into `dst` (replaced). Splits stay as exported:
    they are cut by source video, so no frame of a test video is trained on."""
    if dst.exists():
        shutil.rmtree(dst)
    return {s: convert_split(src / s, dst / s, size) for s in SPLITS if (src / s).is_dir()}
