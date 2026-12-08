from __future__ import annotations

from pathlib import Path

import pytest

from footvision.config import PipelineConfig
from footvision.pipeline.dag import (
    DagError,
    StageContext,
    run_dag,
    select_stages,
    topo_order,
)
from footvision.stages.base import BaseStage, StubStage
from footvision.video import VideoRef


class Recorder(BaseStage):
    """Writes the concatenation of its inputs + a config value; counts its runs."""

    def __init__(self, name: str, inputs: tuple[str, ...] = (), section: str = "ball") -> None:
        self.name = name
        self.inputs = inputs
        self.config_sections = (section,)
        self.runs = 0
        self.extra: Path | None = None

    def external_inputs(self, ctx: StageContext) -> list[Path]:
        return [self.extra] if self.extra else []

    def run(self, ctx: StageContext) -> Path:
        self.runs += 1
        parts = [p.read_text() for p in ctx.inputs.values()]
        out = ctx.out_dir / "out.txt"
        out.write_text("|".join([*parts, f"{self.name}:{ctx.config.ball.max_gap_frames}"]))
        return out


class Stub(StubStage):
    def __init__(self, name: str, inputs: tuple[str, ...]) -> None:
        self.name = name
        self.inputs = inputs


@pytest.fixture
def video(tmp_path: Path) -> VideoRef:
    p = tmp_path / "v.mp4"
    p.write_bytes(b"fake")
    return VideoRef(path=p, video_id="v-1", fingerprint="f" * 64)


def _graph() -> list[Recorder]:
    a = Recorder("a")
    b = Recorder("b", ("a",))
    c = Recorder("c", ("a",))
    d = Recorder("d", ("b", "c"))
    return [a, b, c, d]


def _run(stages, video, config, tmp_path, **kw):  # type: ignore[no-untyped-def]
    return run_dag(stages, video, config, tmp_path / "out" / video.video_id, "pv", **kw)


def test_topo_order_and_cycles() -> None:
    assert topo_order(_graph()) == ["a", "b", "c", "d"]
    x, y = Recorder("x", ("y",)), Recorder("y", ("x",))
    with pytest.raises(DagError, match="cycle"):
        topo_order([x, y])
    with pytest.raises(DagError, match="unknown stage"):
        topo_order([Recorder("z", ("nope",))])


def test_cache_hit_and_config_invalidation(
    video: VideoRef, config: PipelineConfig, tmp_path: Path
) -> None:
    stages = _graph()
    r1 = _run(stages, video, config, tmp_path)
    assert [r.cached for r in r1.results] == [False] * 4
    r2 = _run(stages, video, config, tmp_path)
    assert all(r.cached for r in r2.results)
    assert [s.runs for s in stages] == [1, 1, 1, 1]

    changed = config.model_copy(
        update={"ball": config.ball.model_copy(update={"max_gap_frames": 3})}
    )
    r3 = _run(stages, video, changed, tmp_path)
    assert not any(r.cached for r in r3.results)
    assert (tmp_path / "out" / "v-1" / "d" / "out.txt").read_text().endswith("d:3")


def test_unrelated_section_does_not_invalidate(
    video: VideoRef, config: PipelineConfig, tmp_path: Path
) -> None:
    stages = _graph()
    _run(stages, video, config, tmp_path)
    changed = config.model_copy(
        update={"rally": config.rally.model_copy(update={"serve_timeout_s": 9})}
    )
    assert all(r.cached for r in _run(stages, video, changed, tmp_path).results)


def test_code_version_bump_cascades(
    video: VideoRef, config: PipelineConfig, tmp_path: Path
) -> None:
    stages = _graph()
    _run(stages, video, config, tmp_path)
    stages[1].code_version = "2"  # b changes; its output is identical, so d stays cached
    res = {r.name: r.cached for r in _run(stages, video, config, tmp_path).results}
    assert res == {"a": True, "b": False, "c": True, "d": True}


def test_upstream_artifact_change_cascades(
    video: VideoRef, config: PipelineConfig, tmp_path: Path
) -> None:
    stages = _graph()
    _run(stages, video, config, tmp_path)
    original = stages[0].run

    def run_a(ctx: StageContext) -> Path:
        out = original(ctx)
        out.write_text("different")
        return out

    stages[0].run = run_a  # type: ignore[method-assign]
    stages[0].code_version = "2"
    res = {r.name: r.cached for r in _run(stages, video, config, tmp_path).results}
    assert res == {"a": False, "b": False, "c": False, "d": False}


def test_from_and_only(video: VideoRef, config: PipelineConfig, tmp_path: Path) -> None:
    stages = _graph()
    _run(stages, video, config, tmp_path)
    res = {r.name: r.cached for r in _run(stages, video, config, tmp_path, from_stage="b").results}
    assert res == {"a": True, "b": False, "c": True, "d": False}
    only = _run(stages, video, config, tmp_path, only="c")
    assert [(r.name, r.cached) for r in only.results] == [("c", False)]


def test_only_needs_cached_upstream(
    video: VideoRef, config: PipelineConfig, tmp_path: Path
) -> None:
    with pytest.raises(DagError, match="missing upstream"):
        _run(_graph(), video, config, tmp_path, only="d")


def test_targets_pull_in_ancestors(video: VideoRef, config: PipelineConfig, tmp_path: Path) -> None:
    res = _run(_graph(), video, config, tmp_path, targets=["b"])
    assert [r.name for r in res.results] == ["a", "b"]


def test_stubs_skipped_by_default_and_raise_when_targeted(
    video: VideoRef, config: PipelineConfig, tmp_path: Path
) -> None:
    stages = [Recorder("a"), Stub("s", ("a",)), Recorder("after", ("s",))]
    to_run, _, skipped = select_stages(stages)
    assert to_run == ["a"] and skipped == ["s", "after"]
    with pytest.raises(NotImplementedError):
        _run(stages, video, config, tmp_path, targets=["s"])


def test_external_input_invalidates(
    video: VideoRef, config: PipelineConfig, tmp_path: Path
) -> None:
    a = Recorder("a")
    a.extra = tmp_path / "clicks.json"
    _run([a], video, config, tmp_path)
    assert _run([a], video, config, tmp_path).results[0].cached
    a.extra.write_text("{}")
    assert not _run([a], video, config, tmp_path).results[0].cached


def test_bad_selection_errors() -> None:
    with pytest.raises(DagError, match="unknown stage"):
        select_stages(_graph(), only="nope")
    with pytest.raises(DagError):
        select_stages(_graph(), targets=["b"], only="c")
