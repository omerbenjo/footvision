from __future__ import annotations

from footvision.pipeline.dag import Stage, select_stages, topo_order
from footvision.stages import all_stages


def test_registry_is_a_valid_dag() -> None:
    stages = all_stages()
    assert all(isinstance(s, Stage) for s in stages)
    order = topo_order(stages)
    assert order.index("probe") < order.index("court") < order.index("players")
    assert order.index("ball") < order.index("rally") < order.index("touches")


def test_phase0_default_run() -> None:
    to_run, _, skipped = select_stages(all_stages())
    assert to_run == ["probe", "court", "ball", "rally"]
    assert set(skipped) == {"players", "pose", "touches", "stats", "insights"}
