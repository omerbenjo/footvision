"""Player name assignment (spec user flow step 3).

The user looks at one crop per detected slot and gives each a name and its real slot
(A1 A2 B1 B2). Stored at `outputs/<video>/manual/players.json`:

    {"A1": {"name": "Dana", "slot": "A2"}, "A2": {"name": "Noa", "slot": "A1"}, ...}

It is applied by stats/insights only, so naming never re-runs the GPU stages (ADR-0021).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from footvision.schemas import MatchEvents

SLOT_PATTERN = r"^[AB][12]$"


class SlotName(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=80)
    slot: str = Field(pattern=SLOT_PATTERN)
    player_id: str | None = None  # DB id of the player, when assigned through the API


class Assignment(BaseModel):
    """detected slot -> final slot + name. Final slots must not repeat."""

    model_config = ConfigDict(extra="forbid")
    slots: dict[str, SlotName] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Assignment:
        finals = [v.slot for v in self.slots.values()]
        if len(finals) != len(set(finals)):
            raise ValueError(f"final slots repeat: {finals}")
        for k in self.slots:
            if k not in ("A1", "A2", "B1", "B2"):
                raise ValueError(f"unknown detected slot {k}")
        return self

    def final(self, detected: str) -> str:
        v = self.slots.get(detected)
        return v.slot if v else detected

    def names(self) -> dict[str, str]:
        """final slot -> display name (defaults to the slot label)."""
        out = {s: s for s in ("A1", "A2", "B1", "B2")}
        for v in self.slots.values():
            out[v.slot] = v.name
        return out


def assignment_path(run_dir: Path) -> Path:
    return run_dir / "manual" / "players.json"


def load_assignment(run_dir: Path) -> Assignment:
    path = assignment_path(run_dir)
    if not path.is_file():
        return Assignment()
    return Assignment(slots=json.loads(path.read_text(encoding="utf-8")))


def save_assignment(run_dir: Path, a: Assignment) -> Path:
    path = assignment_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.model_dump(exclude_none=True) for k, v in a.slots.items()}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def remap_events(events: MatchEvents, a: Assignment) -> MatchEvents:
    """Rename players in events to their final slots. A team letter swap (detected A is
    really B) follows from the slots: serving/winner teams are remapped through slot A1."""
    if not a.slots:
        return events
    team_map = {"A": a.final("A1")[0], "B": a.final("B1")[0]}
    data = events.model_dump()
    for r in data["rallies"]:
        for key in ("serving_team", "winner_team"):
            if r.get(key):
                r[key] = team_map[r[key]]
        for t in r["touches"]:
            t["player"] = a.final(t["player"])
            t["probs"] = {a.final(k): v for k, v in t.get("probs", {}).items()}
    return MatchEvents.model_validate(data)


def remap_players(df: pd.DataFrame, a: Assignment) -> pd.DataFrame:
    if not a.slots or df.empty:
        return df
    out = df.copy()
    out["player_id"] = out["player_id"].map(a.final)
    out["team"] = out["player_id"].str[0]
    return out
