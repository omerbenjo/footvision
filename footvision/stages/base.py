"""Shared stage plumbing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from footvision.pipeline.dag import StageContext


class BaseStage:
    """Default implementation of the `Stage` protocol. Subclasses set the class attributes."""

    name: str = ""
    inputs: tuple[str, ...] = ()
    config_sections: tuple[str, ...] = ()
    code_version: str = "1"
    implemented: bool = True
    phase: int = 0  # phase in which the stage is (to be) implemented

    def external_inputs(self, ctx: StageContext) -> list[Path]:
        return []

    def run(self, ctx: StageContext) -> Path:
        raise NotImplementedError(
            f"stage '{self.name}' is a stub; it will be implemented in Phase {self.phase}"
        )


class StubStage(BaseStage):
    implemented = False


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
