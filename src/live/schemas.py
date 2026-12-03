"""
src/live/schemas.py
───────────────────
Request / response contract of the live-session API (/api/v1).

Requests are validated strictly: numbers must be real JSON numbers (no
strings, booleans, NaN or Infinity) and the probability map may only contain
the eight unified emotions.
"""

from __future__ import annotations

from typing import Annotated, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, create_model, model_validator

from config.emotions import UNIFIED_EMOTIONS

Probability = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False, strict=True)]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False, strict=True)]

# One optional field per unified emotion (a missing emotion counts as 0.0);
# any other key is rejected.
EmotionProbabilities = create_model(
    "EmotionProbabilities",
    __config__=ConfigDict(extra="forbid"),
    **{emotion: (Probability, 0.0) for emotion in UNIFIED_EMOTIONS},
)


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

class VisionReading(BaseModel):
    """One face-emotion reading computed in the browser."""
    # null (or omitted) when no face is in view: the browser has no reading then.
    probabilities: Optional[EmotionProbabilities] = None
    quality: Probability
    face_detected: StrictBool
    # Accepted for contract compatibility but never trusted: confidence is
    # recomputed from the probabilities and the server clock replaces captured_at.
    confidence: Optional[Probability] = None
    captured_at: Optional[FiniteFloat] = None

    @model_validator(mode="after")
    def _require_distribution(self) -> "VisionReading":
        # Without a face there is no distribution to check (it is not used either).
        if self.face_detected and (self.probabilities is None
                                   or not 0.5 < sum(self.probabilities.model_dump().values()) < 1.5):
            raise ValueError("probabilities must sum to about 1")
        return self

    def distribution(self) -> Dict[str, float]:
        """Probabilities renormalised to sum to 1, in UNIFIED_EMOTIONS order."""
        if self.probabilities is None:
            return {emotion: 0.0 for emotion in UNIFIED_EMOTIONS}
        raw = self.probabilities.model_dump()
        total = sum(raw.values())
        if total <= 0:
            return {emotion: 0.0 for emotion in UNIFIED_EMOTIONS}
        return {emotion: raw[emotion] / total for emotion in UNIFIED_EMOTIONS}


class TickRequest(BaseModel):
    vision: VisionReading


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------

class HealthModels(BaseModel):
    vision: Literal["browser"]
    audio: str      # loading | ready | unavailable | simulation
    text: str       # loading | ready | unavailable | simulation
    agent: Literal["llm", "template"]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    models: HealthModels


class SessionCreated(BaseModel):
    session_id: str
    max_seconds: int


class AudioReading(BaseModel):
    dominant: str
    confidence: float
    probabilities: Dict[str, float]
    available: bool
    reason: Optional[str]


class TextReading(BaseModel):
    transcript: str
    dominant: str
    confidence: float
    probabilities: Dict[str, float]
    available: bool
    reason: Optional[str]


class AudioResponse(BaseModel):
    audio: AudioReading
    text: TextReading


class FusionReading(BaseModel):
    dominant_emotion: str
    confidence: float
    fused_probabilities: Dict[str, float]
    incongruence_score: Optional[float]     # null with fewer than two modalities
    incongruence_label: str
    active_modalities: List[str]
    modality_weights: Dict[str, float]


class AgentReading(BaseModel):
    message: str
    source: Literal["llm", "template", "safety"]
    trace: List[str]
    escalated: bool


class TickResponse(BaseModel):
    fusion: FusionReading
    agent: AgentReading
    audio: AudioReading
    text: TextReading


class SessionSummary(BaseModel):
    seconds: float
    dominant_emotion: str
    emotion_share: Dict[str, float]
    mean_incongruence: Optional[float]
    high_incongruence_seconds: float
    agent_messages: List[str]


class EndResponse(BaseModel):
    summary: SessionSummary
