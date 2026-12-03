"""
src/api/routes.py
─────────────────
FastAPI route handlers for TriFusion API (mounted at /api/v1).

Endpoints:
  POST /api/v1/analyze/text — text emotion inference + WellnessAgent.
  POST /api/v1/analyze      — deprecated alias of /analyze/text.
  GET  /api/v1/health       — lightweight liveness check.

Vision and audio are NOT available here (they run in the Streamlit process,
which has webcam/mic access); the agent runs its text-only path. For full
trimodal analysis, use the Streamlit dashboard.
"""

import os
import threading
from collections import OrderedDict
from datetime import datetime
from fastapi import APIRouter, HTTPException
from src.api.schemas import AnalyzeRequest, AgentResponse, FusionOutput, ModalityOutput
from src.text.inference import TextInference
from src.agent.state import AgentState, EmotionFrame, ModalityResult
from src.agent.graph import wellness_agent
from config.emotions import UNIFIED_EMOTIONS
import logging

logger = logging.getLogger(__name__)
router = APIRouter()

# Lazy-initialise text inference (avoids loading model at import time)
_text_inference: TextInference = None

# Per-session agent state (caps, rate limit, sticky escalation). Bounded LRU,
# in-process only; frames and transcripts are never retained.
_MAX_SESSIONS = 256
_sessions: "OrderedDict[str, AgentState]" = OrderedDict()
_sessions_lock = threading.Lock()


def get_text_inference() -> TextInference:
    global _text_inference
    if _text_inference is None:
        model_path = os.getenv("TEXT_MODEL_PATH")
        _text_inference = TextInference(model_path=model_path)
    return _text_inference


def _run_agent(session_id: str, frame: EmotionFrame) -> AgentState:
    """Run the agent on one text-only frame, threading state for named sessions."""
    stateful = session_id != "default"
    with _sessions_lock:
        state = _sessions.get(session_id) if stateful else None
    state = (state or AgentState(text_only=True)).model_copy(update={"current_frame": frame})
    state = AgentState(**wellness_agent.invoke(state))
    if stateful:
        with _sessions_lock:
            _sessions[session_id] = state.model_copy(update={"current_frame": None, "session_history": []})
            _sessions.move_to_end(session_id)
            while len(_sessions) > _MAX_SESSIONS:
                _sessions.popitem(last=False)
    return state


@router.post("/analyze/text", response_model=AgentResponse)
def analyze(request: AnalyzeRequest):
    """
    Run text emotion inference + WellnessAgent on a text input.
    Vision and audio are reported as unavailable (no webcam/mic via REST).
    """
    try:
        text_result = get_text_inference().predict(request.text)
    except Exception as e:
        logger.error("Text inference failed: %s", type(e).__name__)
        raise HTTPException(status_code=500, detail="Text inference failed.")

    uniform = {e: 1.0 / len(UNIFIED_EMOTIONS) for e in UNIFIED_EMOTIONS}
    missing = dict(dominant="unknown", confidence=0.0, probabilities=uniform,
                   available=False, status="unavailable")
    text = dict(dominant=text_result["dominant"], confidence=text_result["confidence"],
                probabilities=text_result["probabilities"],
                available=text_result.get("available", True),
                status=text_result.get("status", "valid"))

    frame = EmotionFrame(
        dominant_emotion=text["dominant"],
        confidence=text["confidence"],
        incongruence_score=0.0,   # no multi-modal data via REST
        active_modalities=["text"] if text["available"] else [],
        vision=ModalityResult(quality=0.0, **missing),
        audio=ModalityResult(quality=0.0, **missing),
        text=ModalityResult(quality=text_result.get("quality", 1.0), **text),
        user_text=request.text
    )

    try:
        final_state = _run_agent(request.session_id, frame)
    except Exception as e:
        logger.error("WellnessAgent failed: %s", type(e).__name__)
        raise HTTPException(status_code=500, detail="Agent failed.")

    return AgentResponse(
        emotion_analysis=FusionOutput(
            dominant_emotion=text["dominant"],
            confidence=text["confidence"],
            fused_probabilities=text["probabilities"],
            incongruence_score=0.0,
            incongruence_label="N/A (text-only)",
            vision=ModalityOutput(**missing),
            audio=ModalityOutput(**missing),
            text=ModalityOutput(**text)
        ),
        agent_response=final_state.agent_response,
        intervention_type=final_state.last_intervention or "none",
        escalated=final_state.escalated,
        session_id=request.session_id
    )


@router.post("/analyze", response_model=AgentResponse, deprecated=True, include_in_schema=False)
def analyze_legacy(request: AnalyzeRequest):
    """Backward-compatible alias; use /analyze/text for the honest contract."""
    return analyze(request)


@router.get("/health")
def api_health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}
