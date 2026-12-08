"""Stats engine (Phase 4). Interface only.

Layer 2 of the output (spec "Events, stats and insights"): per player and per pair —
running distance, heatmap, body-part distribution, landing zones of serves and attacks,
point-win percentage on serve and on reception, mean touches per rally.
"""

from __future__ import annotations

from typing import Any

from footvision.schemas import MatchEvents


def compute_stats(events: MatchEvents) -> dict[str, Any]:
    raise NotImplementedError("stats engine: Phase 4")
