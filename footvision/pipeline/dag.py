"""DAG orchestration with a content-addressed cache.

Each stage writes to `outputs/<video_id>/<stage>/` and records a `_meta.json` holding its
cache key. The key hashes:

* the stage name, its `code_version` and a hash of the source file that defines it (so an
  edited stage re-runs even if nobody bumped `code_version`; bump it for logic that lives
  elsewhere, e.g. a helper module or the vendored upstream code),
* the config sections the stage reads,
* the sha256 of every upstream artefact it consumes,
* the video fingerprint,
* any external inputs the stage declares (e.g. the user's court clicks).

Because upstream artefact hashes are part of the key, a change anywhere invalidates exactly
the downstream stages that depend on it. `--from <stage>` forces that stage and everything
downstream of it; `--only <stage>` runs a single stage against cached inputs.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from footvision.config import PipelineConfig
from footvision.video import VideoRef

META_NAME = "_meta.json"
log = logging.getLogger("footvision.pipeline")


@dataclass
class StageContext:
    """Everything a stage needs; stages must not reach outside it."""

    video: VideoRef
    config: PipelineConfig
    run_dir: Path  # outputs/<video_id>/
    out_dir: Path  # outputs/<video_id>/<stage>/
    inputs: dict[str, Path]  # upstream stage name -> its artefact
    pipeline_version: str
    # Runtime options (device, batch size, interactivity). Not part of the cache key:
    # they must not change results.
    options: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Stage(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def inputs(self) -> tuple[str, ...]:
        """Names of upstream stages."""
        ...

    @property
    def config_sections(self) -> tuple[str, ...]: ...

    @property
    def code_version(self) -> str:
        """Bump whenever the stage's logic changes; part of the cache key."""
        ...

    @property
    def implemented(self) -> bool: ...

    def external_inputs(self, ctx: StageContext) -> list[Path]:
        """Files outside the DAG whose content is part of the cache key (may not exist yet)."""
        ...

    def run(self, ctx: StageContext) -> Path:
        """Produce the stage artefact under `ctx.out_dir` and return its path."""
        ...


class DagError(RuntimeError):
    pass


@dataclass(frozen=True)
class StageResult:
    name: str
    artifact: Path
    cached: bool
    elapsed_s: float


@dataclass
class RunReport:
    video_id: str
    pipeline_version: str
    results: list[StageResult] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # not implemented yet

    def to_json(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "pipeline_version": self.pipeline_version,
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "stages": [
                {
                    "name": r.name,
                    "artifact": str(r.artifact),
                    "cached": r.cached,
                    "elapsed_s": round(r.elapsed_s, 3),
                }
                for r in self.results
            ],
            "skipped_not_implemented": self.skipped,
        }


# ----------------------------------------------------------------------------- graph helpers
def _index(stages: Sequence[Stage]) -> dict[str, Stage]:
    by_name: dict[str, Stage] = {}
    for s in stages:
        if s.name in by_name:
            raise DagError(f"duplicate stage name: {s.name}")
        by_name[s.name] = s
    for s in stages:
        for dep in s.inputs:
            if dep not in by_name:
                raise DagError(f"stage '{s.name}' depends on unknown stage '{dep}'")
    return by_name


def topo_order(stages: Sequence[Stage]) -> list[str]:
    """Deterministic topological order (registry order breaks ties). Raises on cycles."""
    by_name = _index(stages)
    order: list[str] = []
    state: dict[str, int] = {}  # 1 = visiting, 2 = done

    def visit(name: str, path: tuple[str, ...]) -> None:
        if state.get(name) == 2:
            return
        if state.get(name) == 1:
            raise DagError("cycle: " + " -> ".join((*path, name)))
        state[name] = 1
        for dep in by_name[name].inputs:
            visit(dep, (*path, name))
        state[name] = 2
        order.append(name)

    for s in stages:
        visit(s.name, ())
    return order


def ancestors(stages: Sequence[Stage], name: str) -> set[str]:
    by_name = _index(stages)
    seen: set[str] = set()
    stack = list(by_name[name].inputs)
    while stack:
        cur = stack.pop()
        if cur not in seen:
            seen.add(cur)
            stack.extend(by_name[cur].inputs)
    return seen


def descendants(stages: Sequence[Stage], name: str) -> set[str]:
    by_name = _index(stages)
    children: dict[str, list[str]] = {n: [] for n in by_name}
    for s in stages:
        for dep in s.inputs:
            children[dep].append(s.name)
    seen: set[str] = set()
    stack = list(children[name])
    while stack:
        cur = stack.pop()
        if cur not in seen:
            seen.add(cur)
            stack.extend(children[cur])
    return seen


# ----------------------------------------------------------------------------- hashing
def hash_artifact(path: Path) -> str:
    """sha256 of a file, or of every file (sorted, with relative names) under a directory."""
    h = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    for f in files:
        if f.name == META_NAME:
            continue
        if path.is_dir():
            h.update(str(f.relative_to(path)).encode())
        with f.open("rb") as fh:
            while block := fh.read(1 << 20):
                h.update(block)
    return h.hexdigest()


def stage_source_hash(stage: Stage) -> str:
    """sha256 of the file defining the stage's class ('' if it cannot be located)."""
    try:
        path = inspect.getsourcefile(type(stage))
    except TypeError:
        return ""
    if path is None:
        return ""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cache_key(
    stage: Stage,
    config: PipelineConfig,
    video: VideoRef,
    input_hashes: Mapping[str, str],
    external: Iterable[Path],
) -> str:
    payload = {
        "stage": stage.name,
        "code_version": stage.code_version,
        "source": stage_source_hash(stage),
        "config": {sec: config.section(sec) for sec in stage.config_sections},
        "inputs": dict(sorted(input_hashes.items())),
        "video": video.fingerprint,
        "external": {
            str(p.name): (hash_artifact(p) if p.exists() else None) for p in sorted(external)
        },
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def read_meta(out_dir: Path) -> dict[str, Any] | None:
    path = out_dir / META_NAME
    if not path.is_file():
        return None
    meta: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return meta


# ----------------------------------------------------------------------------- runner
def select_stages(
    stages: Sequence[Stage],
    targets: Sequence[str] | None = None,
    from_stage: str | None = None,
    only: str | None = None,
) -> tuple[list[str], set[str], list[str]]:
    """Return (stages to execute in order, stages forced to re-run, unimplemented skipped)."""
    by_name = _index(stages)
    order = topo_order(stages)
    for name in [*(targets or []), *([from_stage] if from_stage else []), only]:
        if name is not None and name not in by_name:
            raise DagError(f"unknown stage: {name}")
    if only is not None:
        if targets or from_stage:
            raise DagError("--only cannot be combined with targets or --from")
        return [only], {only}, []

    if targets:
        wanted = set(targets)
        for t in targets:
            wanted |= ancestors(stages, t)
        skipped: list[str] = []
    else:
        # Default: every implemented stage whose whole ancestry is implemented.
        wanted = {
            n
            for n in order
            if by_name[n].implemented and all(by_name[a].implemented for a in ancestors(stages, n))
        }
        skipped = [n for n in order if n not in wanted]

    forced: set[str] = set()
    if from_stage is not None:
        if from_stage not in wanted:
            raise DagError(f"--from {from_stage}: stage is not part of this run")
        forced = ({from_stage} | descendants(stages, from_stage)) & wanted
    return [n for n in order if n in wanted], forced, skipped


def run_dag(
    stages: Sequence[Stage],
    video: VideoRef,
    config: PipelineConfig,
    run_dir: Path,
    pipeline_version: str,
    *,
    targets: Sequence[str] | None = None,
    from_stage: str | None = None,
    only: str | None = None,
    force: bool = False,
    options: dict[str, Any] | None = None,
    on_event: Callable[[str, str, float], None] | None = None,
) -> RunReport:
    """Run the selected stages in order. `on_event(stage, state, elapsed_s)` is called with
    state running / cached / done / failed (progress reporting for the API worker)."""
    by_name = _index(stages)
    to_run, forced, skipped = select_stages(stages, targets, from_stage, only)
    report = RunReport(video.video_id, pipeline_version, skipped=skipped)
    artifacts: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    run_dir.mkdir(parents=True, exist_ok=True)

    def upstream(name: str) -> tuple[Path, str]:
        if name in artifacts:
            return artifacts[name], hashes[name]
        meta = read_meta(run_dir / name)
        if meta is None or not (run_dir / name / meta["artifact"]).exists():
            raise DagError(f"missing upstream artefact for '{name}': run that stage first")
        artifacts[name] = run_dir / name / meta["artifact"]
        hashes[name] = meta["artifact_sha256"]
        return artifacts[name], hashes[name]

    for name in to_run:
        stage = by_name[name]
        out_dir = run_dir / name
        inputs = {dep: upstream(dep)[0] for dep in stage.inputs}
        input_hashes = {dep: upstream(dep)[1] for dep in stage.inputs}
        ctx = StageContext(
            video=video,
            config=config,
            run_dir=run_dir,
            out_dir=out_dir,
            inputs=inputs,
            pipeline_version=pipeline_version,
            options=dict(options or {}),
        )
        key = cache_key(stage, config, video, input_hashes, stage.external_inputs(ctx))
        meta = read_meta(out_dir)
        if (
            not force
            and name not in forced
            and meta is not None
            and meta.get("cache_key") == key
            and (out_dir / meta["artifact"]).exists()
        ):
            artifacts[name] = out_dir / meta["artifact"]
            hashes[name] = meta["artifact_sha256"]
            report.results.append(StageResult(name, artifacts[name], cached=True, elapsed_s=0.0))
            log.info("[%s] cached -> %s", name, artifacts[name])
            if on_event:
                on_event(name, "cached", 0.0)
            continue

        if not stage.implemented:
            raise NotImplementedError(f"stage '{name}' is a stub in this phase")
        out_dir.mkdir(parents=True, exist_ok=True)
        log.info("[%s] running", name)
        if on_event:
            on_event(name, "running", 0.0)
        t0 = time.perf_counter()
        try:
            artifact = stage.run(ctx)
        except Exception:
            if on_event:
                on_event(name, "failed", time.perf_counter() - t0)
            raise
        elapsed = time.perf_counter() - t0
        # External inputs may have been created during the run (interactive tools).
        key = cache_key(stage, config, video, input_hashes, stage.external_inputs(ctx))
        artifact_hash = hash_artifact(artifact)
        (out_dir / META_NAME).write_text(
            json.dumps(
                {
                    "stage": name,
                    "cache_key": key,
                    "code_version": stage.code_version,
                    "artifact": str(artifact.relative_to(out_dir)),
                    "artifact_sha256": artifact_hash,
                    "elapsed_s": round(elapsed, 3),
                    "pipeline_version": pipeline_version,
                    "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        artifacts[name] = artifact
        hashes[name] = artifact_hash
        report.results.append(StageResult(name, artifact, cached=False, elapsed_s=elapsed))
        log.info("[%s] done in %.2fs -> %s", name, elapsed, artifact)
        if on_event:
            on_event(name, "done", elapsed)

    (run_dir / "run.json").write_text(json.dumps(report.to_json(), indent=2) + "\n")
    return report
