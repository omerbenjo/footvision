"""Model weights: download from HuggingFace, record provenance in `weights/manifest.json`,
and verify the sha256 at load time so every run is tied to known bytes."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from footvision.paths import weights_dir

MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class WeightSource:
    """A weights file we know how to fetch."""

    filename: str
    repo_id: str
    revision: str  # pinned commit sha on the HF hub
    license: str


# Upstream beach-volley TrackNetV3 fine-tune (MIT). Pinned to the hub commit inspected in Phase 0.
UPSTREAM_TRACKNET = WeightSource(
    filename="tracknet_best.pt",
    repo_id="deadfast/beach-volley-vision-models",
    revision="b03107eddc5bc32d2f89f70b225e3b67da9c34e7",
    license="MIT",
)


@dataclass(frozen=True)
class UrlSource:
    """A weights file fetched over HTTPS (optionally the single `.onnx` inside a zip)."""

    filename: str
    url: str
    license: str
    md5: str | None = None  # publisher-provided checksum, verified after download
    zip_member_suffix: str | None = None  # extract the one member ending with this


# RF-DETR COCO checkpoints (Apache-2.0), URL + md5 as published in rfdetr 1.13
# (`rfdetr/assets/model_weights.py`). Person class only is used.
RFDETR_SOURCES: dict[str, UrlSource] = {
    "nano": UrlSource(
        "rf-detr-nano.pth",
        "https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth",
        "Apache-2.0",
        md5="fb6504cce7fbdc783f7a46991f07639f",
    ),
    "small": UrlSource(
        "rf-detr-small.pth",
        "https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth",
        "Apache-2.0",
        md5="fb37061c1af7bace359c91b723a8d5c1",
    ),
    "medium": UrlSource(
        "rf-detr-medium.pth",
        "https://repo.roboflow.com/rfdetr/medium_coco/checkpoint_best_regular.pth",
        "Apache-2.0",
        md5="7223f764a87b863f02eb8d52bf0ce2ee",
    ),
    "base": UrlSource(
        "rf-detr-base.pth",
        "https://repo.roboflow.com/rfdetr/rf-detr-base-coco.pth",
        "Apache-2.0",
        md5="b4d3ce46099eaed50626ede388caf979",
    ),
    "large": UrlSource(
        "rf-detr-large.pth",
        "https://repo.roboflow.com/rfdetr/rf-detr-large.pth",
        "Apache-2.0",
        md5="992c8e862aa733a7bb2777e45d49f1a0",
    ),
}

# RTMPose body ONNX exports (Apache-2.0, MMPose), the URLs rtmlib 0.0.15 uses for `Body`.
_MMPOSE_ONNX = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
RTMPOSE_SOURCES: dict[str, UrlSource] = {
    "rtmpose-s": UrlSource(
        "rtmpose-s.onnx",
        _MMPOSE_ONNX + "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
        "Apache-2.0",
        zip_member_suffix=".onnx",
    ),
    "rtmpose-m": UrlSource(
        "rtmpose-m.onnx",
        _MMPOSE_ONNX + "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
        "Apache-2.0",
        zip_member_suffix=".onnx",
    ),
    "rtmpose-x": UrlSource(
        "rtmpose-x.onnx",
        _MMPOSE_ONNX + "rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip",
        "Apache-2.0",
        zip_member_suffix=".onnx",
    ),
}

KNOWN_SOURCES: tuple[WeightSource, ...] = (UPSTREAM_TRACKNET,)


@dataclass(frozen=True)
class ManifestEntry:
    file: str
    source: str
    revision: str
    sha256: str
    size_bytes: int
    license: str
    downloaded_at: str


class WeightsError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def manifest_path(root: Path | None = None) -> Path:
    return (root or weights_dir()) / MANIFEST_NAME


def read_manifest(root: Path | None = None) -> dict[str, ManifestEntry]:
    path = manifest_path(root)
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {e["file"]: ManifestEntry(**e) for e in raw.get("files", [])}


def write_manifest(entries: dict[str, ManifestEntry], root: Path | None = None) -> Path:
    path = manifest_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"files": [asdict(entries[k]) for k in sorted(entries)]}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def manifest_fingerprint(root: Path | None = None) -> str:
    """Stable string over (file, sha256) pairs, used in pipeline_version."""
    entries = read_manifest(root)
    return ";".join(f"{k}:{entries[k].sha256}" for k in sorted(entries))


def pull(sources: tuple[WeightSource, ...] = KNOWN_SOURCES, root: Path | None = None) -> Path:
    """Download every known weights file into `weights/` and update the manifest."""
    from huggingface_hub import hf_hub_download

    root = root or weights_dir()
    root.mkdir(parents=True, exist_ok=True)
    entries = read_manifest(root)
    for src in sources:
        cached = Path(
            hf_hub_download(repo_id=src.repo_id, filename=src.filename, revision=src.revision)
        )
        dest = root / src.filename
        shutil.copyfile(cached, dest)
        entries[src.filename] = ManifestEntry(
            file=src.filename,
            source=f"hf://{src.repo_id}/{src.filename}",
            revision=src.revision,
            sha256=sha256_file(dest),
            size_bytes=dest.stat().st_size,
            license=src.license,
            downloaded_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
    return write_manifest(entries, root)


def md5_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def fetch_url(src: UrlSource, dest: Path) -> None:
    """Download `src` to `dest`, checking the publisher md5 and unpacking zips."""
    if not src.url.startswith("https://"):
        raise WeightsError(f"refusing non-https weights URL: {src.url}")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "download"
        with urllib.request.urlopen(src.url, timeout=60) as resp, raw.open("wb") as out:
            shutil.copyfileobj(resp, out)
        if src.md5 is not None and md5_file(raw) != src.md5:
            raise WeightsError(f"md5 mismatch for {src.url}")
        if src.zip_member_suffix is None:
            shutil.move(raw, dest)
            return
        with zipfile.ZipFile(raw) as zf:
            members = [m for m in zf.namelist() if m.endswith(src.zip_member_suffix)]
            if len(members) != 1:
                raise WeightsError(
                    f"{src.url}: expected one *{src.zip_member_suffix}, got {members}"
                )
            with zf.open(members[0]) as fin, dest.open("wb") as fout:
                shutil.copyfileobj(fin, fout)


def pull_urls(sources: list[UrlSource], root: Path | None = None) -> Path:
    """Download URL-hosted weights (RF-DETR, RTMPose) and record them in the manifest."""
    root = root or weights_dir()
    root.mkdir(parents=True, exist_ok=True)
    entries = read_manifest(root)
    for src in sources:
        dest = root / src.filename
        fetch_url(src, dest)
        entries[src.filename] = ManifestEntry(
            file=src.filename,
            source=src.url,
            revision=src.md5 or "",
            sha256=sha256_file(dest),
            size_bytes=dest.stat().st_size,
            license=src.license,
            downloaded_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
    return write_manifest(entries, root)


def verified_path(path: Path) -> Path:
    """Return `path` if it is listed in its directory's manifest and the sha256 matches."""
    if not path.is_file():
        raise WeightsError(f"weights not found: {path}. Run `footvision weights pull`.")
    entries = read_manifest(path.parent)
    entry = entries.get(path.name)
    if entry is None:
        raise WeightsError(
            f"{path.name} is not listed in {manifest_path(path.parent)}; "
            "refusing to load unverified weights. Run `footvision weights pull`."
        )
    actual = sha256_file(path)
    if actual != entry.sha256:
        raise WeightsError(
            f"sha256 mismatch for {path}: manifest {entry.sha256[:12]}..., file {actual[:12]}..."
        )
    return path


def pinned_path(path: Path, sha256: str) -> Path:
    """Return `path` if its sha256 equals `sha256` (a local checkpoint pinned in the config)."""
    if not path.is_file():
        raise WeightsError(f"weights not found: {path}")
    actual = sha256_file(path)
    if actual != sha256:
        raise WeightsError(
            f"sha256 mismatch for {path}: config {sha256[:12]}..., file {actual[:12]}..."
        )
    return path
