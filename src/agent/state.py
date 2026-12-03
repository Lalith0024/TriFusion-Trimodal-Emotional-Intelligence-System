"""
src/agent/state.py
──────────────────
Pydantic state schema for the WellnessAgent LangGraph.

LangGraph requires a typed state object that is passed between nodes.
Every node receives the full state, mutates specific fields, and returns
the updated state. Pydantic provides automatic validation and JSON serialisation.

Key design decisions:
  • EmotionFrame captures one complete trimodal analysis snapshot.
  • AgentState tracks the full session context across multiple frames.
  • session_history keeps the most recent frames (capped) for timelines.
  • consecutive_high_incongruence is used by emotion_router to trigger a
    gentle check-in (threshold from config, default 3 consecutive frames).
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class ModalityResult(BaseModel):
    """Per-modality emotion inference output."""
    dominant:      str
    confidence:    float
    probabilities: Dict[str, float]
    available:     bool = True
    quality:       float = 1.0
    status:        str = "valid"


class EmotionFrame(BaseModel):
    """
    A single snapshot of trimodal emotion analysis.
    One frame is produced per analysis cycle (~3 seconds in real-time).
    """
    timestamp:          str = Field(default_factory=lambda: datetime.now().isoformat())
    dominant_emotion:   str
    confidence:         float
    incongruence_score: Optional[float] = None
    active_modalities:  List[str] = Field(default_factory=list)
    vision:             ModalityResult
    audio:              ModalityResult
    text:               ModalityResult
    # The verbatim text transcribed in this frame (from Whisper)
    user_text:          str = ""


SESSION_HISTORY_MAX = 50   # frames kept per session (bounds memory and serialisation cost)


class AgentState(BaseModel):
    """
    Full session state threaded through every LangGraph node.

    Fields:
        current_frame:                 Latest EmotionFrame from FusionInference.
        session_history:               Last SESSION_HISTORY_MAX EmotionFrames.
        consecutive_high_incongruence: Streak counter; reset when the score drops or a check-in fires.
        intervention_count:            Generated messages this session (LLM or template fallback).
        last_intervention:             Tool name of the last message delivered.
        escalated:                     True once crisis escalation fired; sticky for the session.
        agent_response:                Text currently shown to the user.
        message_source:                "llm" (planner message that passed the output guard) |
                                       "template" (pre-written text) | "safety" (crisis resources).
        routing_decision:              Internal routing signal between nodes.
        pending_message:               Planner-written message handed to the tool node (transient).
        last_llm_at:                   Epoch seconds of the last generated message (rate limit).
        last_message_emotion:          Emotion the last generated message responded to.
        text_only:                     True for the REST text API (allows a single-modality path).
        decision_trace:                Short human-readable trace of the latest decision (for UI).
    """
    current_frame:                  Optional[EmotionFrame]   = None
    session_history:                List[EmotionFrame]       = Field(default_factory=list)
    consecutive_high_incongruence:  int                      = 0
    intervention_count:             int                      = 0
    last_intervention:              Optional[str]            = None
    escalated:                      bool                     = False
    agent_response:                 str                      = ""
    message_source:                 str                      = "template"
    routing_decision:               Optional[str]            = None
    pending_message:                str                      = ""
    last_llm_at:                    float                    = 0.0
    last_message_emotion:           Optional[str]            = None
    text_only:                      bool                     = False
    decision_trace:                 List[str]                = Field(default_factory=list)
