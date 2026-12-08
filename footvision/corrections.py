"""User corrections of touches (spec: review screen, active learning).

Stored at `outputs/<video_id>/manual/touch_corrections.json` as
`{touch_id: {"player": "B1", "body_part": "head", "type": "attack"}}` (any subset), in
FINAL slot space (after the name assignment). They are an external input of `stats`, so a
correction re-runs only `stats` and `insights`; the model's own `match_events.json` is kept
as is for evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from footvision.schemas import BodyPart, MatchEvents, TouchType


class TouchCorrection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    player: str | None = Field(default=None, pattern=r"^[AB][12]$")
    body_part: BodyPart | None = None
    type: TouchType | None = None


def corrections_path(run_dir: Path) -> Path:
    return run_dir / "manual" / "touch_corrections.json"


def load_corrections(run_dir: Path) -> dict[str, TouchCorrection]:
    path = corrections_path(run_dir)
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: TouchCorrection.model_validate(v) for k, v in raw.items()}


def save_corrections(run_dir: Path, corr: dict[str, TouchCorrection]) -> Path:
    path = corrections_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.model_dump(mode="json", exclude_none=True) for k, v in sorted(corr.items())}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def apply_corrections(events: MatchEvents, corr: dict[str, TouchCorrection]) -> MatchEvents:
    if not corr:
        return events
    data: dict[str, Any] = events.model_dump()
    for r in data["rallies"]:
        for t in r["touches"]:
            c = corr.get(t.get("touch_id") or "")
            if c is None:
                continue
            for k, v in c.model_dump(exclude_none=True).items():
                t[k] = v
            t["corrected"] = True
    return MatchEvents.model_validate(data)
