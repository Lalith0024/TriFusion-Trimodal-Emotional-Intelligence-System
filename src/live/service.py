"""
src/live/service.py
───────────────────
The operations behind the live-session routes. HTTP concerns (status codes,
body limits) stay in src/api/live_routes.py; this module decides what happens
to a clip of audio, what a tick computes and what a session summary contains.

Privacy: nothing here logs transcripts, audio or emotions — only a session id
prefix and timings — and nothing is written to disk or to Redis.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Callable, Mapping, Optional

import numpy as np

from config.emotions import UNIFIED_EMOTIONS
from src.fusion.inference import FusionInference
from src.live.agent import AgentRunner, idle_output
from src.live.config import (
    MAX_TRANSCRIPT_CHARS, MIN_AUDIO_SAMPLES, MIN_MODALITY_QUALITY, SAMPLE_RATE, LiveSettings,
)
from src.live.models import ModelService
from src.live.schemas import VisionReading
from src.live.sessions import LiveSession, SessionStore
from src.pipeline.result_contract import audio_quality, normalize_audio, unavailable_result

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result shaping
# ---------------------------------------------------------------------------

def vision_result(reading: VisionReading, received_at: float) -> dict:
    """Browser face reading → the result shape FusionInference.fuse() consumes."""
    if not reading.face_detected:
        return unavailable_result("no_face", captured_at=received_at)
    if reading.quality < MIN_MODALITY_QUALITY:
        return unavailable_result("low_quality", captured_at=received_at)
    probabilities = reading.distribution()
    dominant = max(probabilities, key=probabilities.get)
    return {
        "probabilities": probabilities, "dominant": dominant, "confidence": probabilities[dominant],
        "status": "valid", "available": True, "quality": reading.quality,
        "model_reliability": 1.0, "reason": None, "captured_at": received_at,
    }


def _settle(result: Mapping, captured_at: float) -> dict:
    """
    Stamp a model result with the server receive time. An unusable result is
    reduced to the canonical unavailable shape (no leftover probabilities),
    keeping only its reason and, for text, the transcript.
    """
    if result.get("available"):
        return {**result, "captured_at": captured_at}
    reason = result.get("reason") or "unavailable"
    if reason == "speech":               # AudioInference: speech was heard, but too quiet to use
        reason = "low_quality"
    extra = {"text": result["text"]} if "text" in result else {}
    return unavailable_result(reason, captured_at=captured_at, **extra)


def _probabilities(values: Mapping) -> dict:
    return {emotion: round(float(values.get(emotion, 0.0)), 4) for emotion in UNIFIED_EMOTIONS}


def public_audio(result: Mapping) -> dict:
    available = bool(result.get("available"))
    return {
        "dominant": result.get("dominant", "unknown"),
        "confidence": round(float(result.get("confidence", 0.0)), 4),
        "probabilities": _probabilities(result.get("probabilities", {})),
        "available": available,
        "reason": None if available else (result.get("reason") or "unavailable"),
    }


def public_text(result: Mapping) -> dict:
    return {"transcript": str(result.get("text") or "")[:MAX_TRANSCRIPT_CHARS], **public_audio(result)}


def public_fusion(fusion: Mapping) -> dict:
    score = fusion.get("incongruence_score")
    return {
        "dominant_emotion": fusion.get("dominant_emotion", "unknown"),
        "confidence": round(float(fusion.get("confidence", 0.0)), 4),
        "fused_probabilities": _probabilities(fusion.get("fused_probabilities", {})),
        "incongruence_score": None if score is None else round(float(score), 4),
        "incongruence_label": fusion.get("incongruence_label", "INSUFFICIENT DATA"),
        "active_modalities": list(fusion.get("active_modalities", [])),
        "modality_weights": {name: round(float(weight), 4)
                             for name, weight in fusion.get("modality_weights", {}).items()},
    }


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class LiveService:
    def __init__(self, settings: Optional[LiveSettings] = None,
                 clock: Callable[[], float] = time.monotonic):
        self.settings = settings or LiveSettings.from_env()
        self.clock = clock               # monotonic: TTLs, rate limits, intervals, summaries
        self.models = ModelService(self.settings)
        self.sessions = SessionStore(self.settings, clock)
        self.agent = AgentRunner(self.settings, clock)
        self.fusion = FusionInference(os.getenv("FUSION_MODEL_PATH", "models/fusion/fusion_mlp.pth"))

    def health(self) -> dict:
        """Cheap by design: reads flags only, never touches a model."""
        body = {"status": "ok", "models": {
            "vision": "browser",
            **self.models.statuses(),
            "agent": "llm" if os.getenv("GROQ_API_KEY") else "template",
        }}
        errors = self.models.load_errors()
        if errors:
            body["errors"] = errors      # type and message only, no paths, no user data
        return body

    def create_session(self) -> LiveSession:
        """Raises SessionCapReached when every slot is in use."""
        session = self.sessions.create()
        self.models.warm()               # a session is about to need the models
        logger.info("Live session %s created (%d active)", session.id[:6], len(self.sessions))
        return session

    def process_audio(self, session: LiveSession, pcm: bytes, received_at: float) -> dict:
        """
        One clip of little-endian int16 PCM (16 kHz mono) → voice emotion and
        transcript → text emotion, stored on the session for fusion.
        Blocking (runs the models): call it via run_in_threadpool.
        """
        started = time.perf_counter()
        waveform = normalize_audio(np.frombuffer(pcm, dtype="<i2"))
        timings: dict = {}
        if waveform.size < MIN_AUDIO_SAMPLES:
            audio, text = unavailable_result("too_short"), unavailable_result("too_short", text="")
        elif audio_quality(waveform)["status"] == "silence":
            audio, text = unavailable_result("silence"), unavailable_result("silence", text="")
        else:
            audio, text, timings = self.models.analyze(waveform)

        audio, text = _settle(audio, received_at), _settle(text, received_at)
        transcript = str(text.get("text") or "")[:MAX_TRANSCRIPT_CHARS]
        session.store_audio(audio, text, transcript, self.agent.is_crisis(transcript))
        logger.info(
            "Live audio sid=%s clip=%.2fs wait=%.0fms audio=%.0fms text=%.0fms total=%.0fms",
            session.id[:6], waveform.size / SAMPLE_RATE, timings.get("wait_ms", 0.0),
            timings.get("audio_ms", 0.0), timings.get("text_ms", 0.0),
            (time.perf_counter() - started) * 1000,
        )
        return {"audio": public_audio(audio), "text": public_text(text)}

    def tick(self, session: LiveSession, reading: VisionReading, received_at: float) -> dict:
        """Fuse the browser's face reading with the stored audio/text. Never blocks."""
        vision = vision_result(reading, received_at)
        with session.lock:
            audio, text = session.audio, session.text
        fusion = self.fusion.fuse(vision, audio, text)
        session.record_fusion(self.clock(), fusion)
        self.agent.maybe_start(session, fusion, vision, audio, text)
        with session.lock:
            agent = session.agent_output
        return {
            "fusion": public_fusion(fusion),
            "agent": agent or idle_output(),
            "audio": public_audio(audio),
            "text": public_text(text),
        }

    def end_session(self, session: LiveSession) -> Optional[dict]:
        """Summary of the session, which is then freed; None if it was already gone."""
        if self.sessions.pop(session.id) is None:
            return None
        summary = session.summary(self.clock())
        session.close()
        logger.info("Live session %s ended after %.1fs", session.id[:6], summary["seconds"])
        return summary

    def shutdown(self) -> None:
        self.sessions.close()
