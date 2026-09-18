"""Runtime model identity and readiness contracts.

Path existence is not model readiness. ``ModelStatus`` records what was
requested and what was actually loaded so every consumer can be truthful.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Optional


ModelMode = Literal["trained", "fallback", "deterministic", "simulation", "unavailable"]


@dataclass(frozen=True)
class ModelStatus:
    modality: str
    requested_source: str
    loaded_source: Optional[str]
    mode: ModelMode
    label_count: int
    device: str
    ready: bool
    warning: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)
