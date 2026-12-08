"""Model weights: download from HuggingFace, record provenance in `weights/manifest.json`,
and verify the sha256 at load time so every run is tied to known bytes."""

from __future__ import annotations

import hashlib
import json
import shutil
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
