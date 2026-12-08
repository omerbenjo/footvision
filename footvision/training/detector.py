"""Fine-tune RF-DETR on a Roboflow COCO export (Apache-2.0 training code, no Ultralytics).

`merge_classes` rewrites an export into a one-class training set (e.g. `player_a` and
`player_b` -> `player`: which team is which comes from the court side in the pipeline). Images
are symlinked, annotations rewritten in Roboflow's layout (category 0 is the supercategory,
the class is id 1). `train` runs RF-DETR's own trainer from a sha256-verified COCO checkpoint.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from footvision.training.coco_inspect import ANNOTATIONS

SPLITS = ("train", "valid", "test")


def merge_classes(
    src: Path,
    dst: Path,
    name: str,
    keep: set[str] | None = None,
    limit: int | None = None,
) -> dict[str, dict[str, int]]:
    """One-class copy of `src` in `dst`; `keep` = source classes to map (default: all)."""
    summary: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        ann_path = src / split / ANNOTATIONS
        if not ann_path.is_file():
            continue
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in data["categories"]}
        images = data["images"][:limit] if limit else data["images"]
        ids = {im["id"] for im in images}
        anns = [
            {**a, "category_id": 1}
            for a in data["annotations"]
            if a["image_id"] in ids and (keep is None or cats[a["category_id"]] in keep)
        ]
        out = dst / split
        out.mkdir(parents=True, exist_ok=True)
        for im in images:
            link = out / im["file_name"]
            if not link.exists():
                link.symlink_to((src / split / im["file_name"]).resolve())
        merged = {
            "info": data.get("info", {}),
            "licenses": data.get("licenses", []),
            "categories": [
                {"id": 0, "name": f"{name}s", "supercategory": "none"},
                {"id": 1, "name": name, "supercategory": f"{name}s"},
            ],
            "images": images,
            "annotations": [{**a, "id": i} for i, a in enumerate(anns)],
        }
        (out / ANNOTATIONS).write_text(json.dumps(merged), encoding="utf-8")
        summary[split] = {"images": len(images), "boxes": len(anns)}
    if "train" not in summary or "valid" not in summary:
        raise FileNotFoundError(f"{src} needs train/ and valid/ with {ANNOTATIONS}")
    return summary


@dataclass(frozen=True)
class DetectorTraining:
    model_size: str
    weights: Path
    dataset_dir: Path
    output_dir: Path
    epochs: int = 20
    batch_size: int = 4
    grad_accum_steps: int = 4
    lr: float = 1e-4
    device: str = "auto"
    num_workers: int = 2

    def train_kwargs(self) -> dict[str, Any]:
        return {
            "dataset_dir": str(self.dataset_dir),
            "output_dir": str(self.output_dir),
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "grad_accum_steps": self.grad_accum_steps,
            "lr": self.lr,
            "num_workers": self.num_workers,
            "tensorboard": False,
            "wandb": False,
            **({} if self.device == "auto" else {"device": self.device}),
        }


def train(spec: DetectorTraining) -> None:  # pragma: no cover - needs rfdetr and a GPU-sized run
    import rfdetr

    from footvision.players.detect import RFDETR_CLASSES

    cls: Any = getattr(rfdetr, RFDETR_CLASSES[spec.model_size])
    spec.output_dir.mkdir(parents=True, exist_ok=True)
    model = cls(pretrain_weights=str(spec.weights))
    model.train(**spec.train_kwargs())
