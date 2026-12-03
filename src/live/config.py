"""
src/live/config.py
──────────────────
Settings and wire limits for the live-session API.

Environment variables (all optional):
  MAX_LIVE_SESSIONS     concurrent sessions before POST /sessions answers 429   (3)
  AUDIO_WORKERS         model inferences allowed to run at once, process-wide   (1)
  AGENT_MIN_INTERVAL_S  minimum seconds between WellnessAgent runs per session  (10)
  TORCH_THREADS         intra-op threads torch may use                          (2)
  SIMULATION_MODE       true → no models are loaded, audio/text are synthetic
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

SAMPLE_RATE = 16_000                      # Hz, mono — what every server-side model consumes
MAX_AUDIO_SECONDS = 5
MAX_AUDIO_BYTES = MAX_AUDIO_SECONDS * SAMPLE_RATE * 2   # little-endian int16
MIN_AUDIO_SAMPLES = SAMPLE_RATE // 2      # under 0.5 s there is nothing to analyse
MAX_TICK_BYTES = 4096                     # a tick is ~300 bytes of JSON
MAX_TRANSCRIPT_CHARS = 500                # per clip, in responses and in agent context
MIN_MODALITY_QUALITY = 0.25               # same availability gate as the audio/vision inference
HIGH_INCONGRUENCE = 0.7                   # "HIGH DISAGREEMENT" band of get_incongruence_label
MAX_TICK_GAP_S = 2.0                      # longest gap one tick is credited for in the summary

# secrets.token_urlsafe(16) → 22 URL-safe characters
SESSION_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{22}")

_TRUTHY = ("true", "1", "t")


def simulation_mode() -> bool:
    """Same truthy set as src/pipeline/manager.py. Read at call time, not import time."""
    return os.environ.get("SIMULATION_MODE", "false").strip().lower() in _TRUTHY


def _env_number(name: str, default: float, minimum: float, maximum: float) -> float:
    """A bad or out-of-range value falls back to / is clamped into the safe range."""
    try:
        value = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
    if value != value:                    # NaN
        return default
    return max(minimum, min(maximum, value))


@dataclass(frozen=True)
class LiveSettings:
    max_sessions: int = 3
    max_seconds: int = 45                 # fixed by the frontend contract
    grace_seconds: int = 30               # a session is freed max_seconds + grace after creation
    audio_workers: int = 1
    agent_min_interval_s: float = 10.0
    torch_threads: int = 2
    ticks_per_second: int = 5

    @property
    def ttl_seconds(self) -> float:
        return self.max_seconds + self.grace_seconds

    @classmethod
    def from_env(cls) -> "LiveSettings":
        return cls(
            max_sessions=int(_env_number("MAX_LIVE_SESSIONS", 3, 1, 256)),
            audio_workers=int(_env_number("AUDIO_WORKERS", 1, 1, 16)),
            agent_min_interval_s=_env_number("AGENT_MIN_INTERVAL_S", 10.0, 0.0, 3600.0),
            torch_threads=int(_env_number("TORCH_THREADS", 2, 1, 64)),
        )
