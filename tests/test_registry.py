from __future__ import annotations

from footvision.pipeline.dag import Stage, select_stages, topo_order
from footvision.stages import all_stages


def test_registry_is_a_valid_dag() -> None:
    stages = all_stages()
    assert all(isinstance(s, Stage) for s in stages)
    order = topo_order(stages)
    assert order.index("probe") < order.index("court") < order.index("players")
    assert order.index("ball") < order.index("rally") < order.index("touches")


def test_default_run_covers_every_implemented_stage() -> None:
    stages = all_stages()
    to_run, _, skipped = select_stages(stages)
    assert set(to_run) == {s.name for s in stages if s.implemented}
    assert set(skipped) == {s.name for s in stages if not s.implemented}
    assert {"probe", "court", "motion", "ball", "players", "rally"} <= set(to_run)
