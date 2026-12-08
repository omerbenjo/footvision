"""Insight rules (Phase 4): one module per rule.

Each rule receives the stats and returns a structured result (rule_id, payload, clip refs).
An LLM only phrases rule results into text; it never invents numbers, and only numeric
results and names are sent to it (no images or video).
"""

from __future__ import annotations

from typing import Any, Protocol


class InsightRule(Protocol):
    rule_id: str

    def evaluate(self, stats: dict[str, Any]) -> dict[str, Any] | None: ...
