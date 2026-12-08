"""Fine-tune launcher: runs the upstream TrackNetV3 fine-tune script (WBCE loss, mixup,
encoder freeze, cosine LR; `vendor/.../scripts/finetune_tracknet.py`, unmodified) on a
dataset built by `training.dataset`, after re-checking the test-set guard and the sha256 of
the starting checkpoint.

Meant for a GPU machine (spec: hourly cloud GPU or Colab). `--dry-run` prints the command.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from footvision.evaluation.manifest import EvalManifest, LeakedTestVideoError
from footvision.paths import vendor_dir
from footvision.training.guard import test_fingerprints
from footvision.weights import verified_path


@dataclass(frozen=True)
class FinetuneArgs:
    dataset_dir: Path
    pretrained: Path
    save_dir: Path
    epochs: int = 30
    batch_size: int = 10
    lr: float = 1e-4
    val_rallies: int = 0
    fast: bool = False  # read preprocessed .npz (run the upstream preprocess first)
    preprocessed_dir: Path | None = None


def check_dataset(dataset_dir: Path, manifest: EvalManifest, base: Path) -> int:
    """Re-run the guard on the fingerprints recorded at build time. Returns #videos."""
    meta_path = dataset_dir / "dataset.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} missing: build with `footvision train dataset`")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fps = test_fingerprints(manifest, base)
    used = [v for v in meta["videos"] if "fingerprint" in v]
    for v in used:
        if v["fingerprint"] in fps:
            raise LeakedTestVideoError(f"{v['video']} matches test video {fps[v['fingerprint']]}")
    return len(used)


def command(a: FinetuneArgs) -> list[str]:
    script = vendor_dir() / "scripts" / "finetune_tracknet.py"
    cmd = [
        sys.executable, str(script),
        "--data_dir", str(a.dataset_dir.resolve()),
        "--pretrained", str(verified_path(a.pretrained).resolve()),
        "--epochs", str(a.epochs),
        "--batch_size", str(a.batch_size),
        "--lr", str(a.lr),
        "--val_rallies", str(a.val_rallies),
        "--save_dir", str(a.save_dir.resolve()),
    ]  # fmt: skip
    if a.fast:
        cmd += [
            "--fast",
            "--preprocessed_dir",
            str((a.preprocessed_dir or a.dataset_dir).resolve()),
        ]
    return cmd
