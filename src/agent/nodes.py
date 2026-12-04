"""
src/agent/nodes.py
──────────────────
LangGraph node functions for WellnessAgent.

  emotion_router        → deterministic safety gates + routing (never calls the LLM)
  intervention_planner  → picks the tool; ONE structured LLM call (tool + message)
                          with a rule-based + template fallback
  six tool nodes        → deliver the planned (or templated) message for their tool
  escalation_node       → static crisis resources (self-harm language; sticky)
  check_in_node         → static gentle check-in (sustained incongruence)
  idle_node             → startup text / keep last message / post-cap message
  memory_writer         → appends current_frame to the capped session_history
"""

import logging
import re
import time
from typing import Optional

from src.agent.state import AgentState, SESSION_HISTORY_MAX
from src.agent.prompts import CAP_MESSAGE, IDLE_MESSAGE
from src.agent.guard import check_message
from src.agent.tools import (
    CONFIG, AGENT_CFG, plan_intervention, template_message,
    escalation_response, check_in_response,
)
from config.emotions import EMOTION_TO_INTERVENTION, EMOTION_SEVERITY

logger = logging.getLogger(__name__)

_THRESHOLDS           = CONFIG.get("thresholds", {})
_INCONGRUENCE_HIGH    = _THRESHOLDS.get("incongruence_high", 0.7)
_CHECK_IN_FRAMES      = _THRESHOLDS.get("escalation_consecutive_frames", 3)
_MIN_CONFIDENCE       = _THRESHOLDS.get("confidence_min", 0.4)
_MAX_INTERVENTIONS    = AGENT_CFG.get("max_intervention_count", 5)
_MIN_INTERVAL_S       = AGENT_CFG.get("min_seconds_between_llm_calls", 30)
_PLANNER_MIN_CONF     = AGENT_CFG.get("planner_min_confidence", 0.6)
_MIN_MODALITY_QUALITY = 0.25
_TRACE_MAX            = 8

# Self-harm / suicidal phrasing. Deliberately broad: a false positive shows
# support resources, a false negative misses someone in crisis.
_CRISIS_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    r"\b(kill|hurt|harm|cut)(ing)?\s+my\s?self\b",
    r"\bsuicid(e|al)\b",
    r"\bself[\s-]?harm",
    r"\bend(ing)?\s+(it\s+all|my\s+(own\s+)?life)\b",
    r"\btak(e|ing)\s+my\s+(own\s+)?life\b",
    r"\b(want|wanna|wish|going|ready)\s+(to\s+)?(die|be\s+dead)\b",
    r"\bwish\s+i\s+(was|were)\s+(dead|never\s+born)\b",
    r"\bwish\s+i\s+(wasn'?t|weren'?t|was\s+not|were\s+not)\s+(alive|here|around|born)\b",
    r"\bwish\s+i\s+could\s+(just\s+)?(die|disappear\s+forever)\b",
    r"\b(rather|better)\s+be\s+dead\b",
    r"\bdon'?t\s+want\s+to\s+wake\s+up\b",
    r"\bwant\s+(it\s+all|everything|my\s+life)\s+to\s+(end|be\s+over)\b",
    r"\b(isn'?t|is\s+not|no\s+longer)\s+worth\s+living\b",
    r"\b(kms|unalive)\b",
    r"\bbetter\s+off\s+(dead|without\s+me)\b",
    r"\b(no|any)\s+(reason|point)\s+(to|in)\s+(live|living|go(ing)?\s+on)\b",
    r"\b(can'?t|cannot|can\s+not)\s+go\s+on\b(?!\s+(a|an|the|to|vacation|holiday|stage)\b)",
    r"\bdon'?t\s+want\s+to\s+(live|be\s+alive|exist|be\s+here\s+any\s?more)\b",
    r"\bnot\s+worth\s+living\b",
)]

# Rule-based alternative when the preferred tool was the last one used.
_ROTATION = {
    "breathing_exercise":     "grounding_technique",
    "grounding_technique":    "breathing_exercise",
    "affirmation_generator":  "music_recommendation",
    "cognitive_reframe":      "affirmation_generator",
    "music_recommendation":   "affirmation_generator",
    "positive_reinforcement": "music_recommendation",
}

_now = time.time   # indirection so tests can control the clock


def is_crisis_text(text: str) -> bool:
    """True when the transcript contains self-harm / suicidal language."""
    normalized = (text or "").replace("’", "'")
    return any(p.search(normalized) for p in _CRISIS_PATTERNS)


def _trace(state: AgentState, entry: str) -> None:
    if len(state.decision_trace) < _TRACE_MAX:
        state.decision_trace.append(entry[:240])


# ---------------------------------------------------------------------------
# Routing node — deterministic, no LLM
# ---------------------------------------------------------------------------

def emotion_router(state: AgentState) -> AgentState:
    """
    Gates, in order:
      1. No frame                          → idle
      2. Session already crisis-escalated  → escalate (sticky)
      3. Self-harm language in transcript  → escalate (before any confidence gate)
      4. Too few valid modalities / low confidence → idle
      5. N consecutive high-incongruence frames    → check_in
      6. Session cap / min interval / unchanged emotion → idle (keep last message)
      7. Otherwise                         → plan (intervention_planner)
    """
    state.decision_trace = []
    state.pending_message = ""

    def route(decision: str, reason: str) -> AgentState:
        state.routing_decision = decision
        _trace(state, reason)
        _trace(state, f"route: {decision}")
        return state

    frame = state.current_frame
    if frame is None:
        return route("idle", "gate: no frame yet")
    if state.escalated:
        return route("escalate", "gate: session already escalated")
    if is_crisis_text(frame.user_text):
        return route("escalate", "gate: self-harm language in transcript")

    valid = [name for name, m in (("vision", frame.vision), ("audio", frame.audio), ("text", frame.text))
             if m.available and m.quality >= _MIN_MODALITY_QUALITY]
    enough = valid == ["text"] if state.text_only else len(valid) >= 2
    if not enough:
        state.consecutive_high_incongruence = 0
        return route("idle", f"gate: insufficient modalities ({', '.join(valid) or 'none'})")
    if frame.confidence < _MIN_CONFIDENCE:
        state.consecutive_high_incongruence = 0
        return route("idle", f"gate: confidence {frame.confidence:.2f} < {_MIN_CONFIDENCE}")
    _trace(state, f"gate: confidence {frame.confidence:.2f} ≥ {_MIN_CONFIDENCE}")

    incongruence = frame.incongruence_score or 0.0
    if incongruence >= _INCONGRUENCE_HIGH:
        state.consecutive_high_incongruence += 1
    else:
        state.consecutive_high_incongruence = 0
    if state.consecutive_high_incongruence >= _CHECK_IN_FRAMES:
        return route("check_in", f"gate: {state.consecutive_high_incongruence} consecutive frames "
                                 f"with incongruence ≥ {_INCONGRUENCE_HIGH}")

    if state.intervention_count >= _MAX_INTERVENTIONS:
        return route("capped", f"gate: session cap {_MAX_INTERVENTIONS} reached")
    wait = _MIN_INTERVAL_S - (_now() - state.last_llm_at)
    if wait > 0:
        return route("hold", f"gate: rate limit, {wait:.0f}s until next message")
    # Same emotion and nothing new said: keep the last message. New speech always gets an answer.
    if (frame.dominant_emotion == state.last_message_emotion and incongruence < _INCONGRUENCE_HIGH
            and not (frame.user_text or "").strip()):
        return route("hold", f"gate: emotion unchanged ({frame.dominant_emotion}), nothing new said")
    return route("plan", f"gate: emotion {frame.dominant_emotion}, incongruence {incongruence:.2f}")


# ---------------------------------------------------------------------------
# Planner node — the only node that may call the LLM (at most once)
# ---------------------------------------------------------------------------

def rule_based_tool(emotion: str, last_intervention: Optional[str]) -> str:
    """Emotion → tool lookup, rotating away from the last-used tool."""
    tool = EMOTION_TO_INTERVENTION.get(emotion, "affirmation_generator")
    return _ROTATION[tool] if tool == last_intervention else tool


def intervention_planner(state: AgentState) -> AgentState:
    """
    Ask the LLM for a structured InterventionChoice (tool + message) in one call.
    Fall back to the rule-based tool and its template when the LLM is unavailable,
    invalid, under-confident, or picks celebration for a distressed user.
    """
    frame = state.current_frame
    emotion = frame.dominant_emotion
    tool = rule_based_tool(emotion, state.last_intervention)

    choice = plan_intervention(
        emotion=emotion, confidence=frame.confidence,
        incongruence=frame.incongruence_score or 0.0,
        vision=frame.vision.dominant, audio=frame.audio.dominant, text=frame.text.dominant,
        last_intervention=state.last_intervention or "none",
        suggested=tool, user_text=frame.user_text,
    )
    if choice is None:
        _trace(state, f"planner: no LLM result — rule-based {tool} (template)")
    elif choice.confidence < _PLANNER_MIN_CONF:
        _trace(state, f"planner: llm confidence {choice.confidence:.2f} < {_PLANNER_MIN_CONF} — rule-based {tool} (template)")
    elif choice.tool == "positive_reinforcement" and EMOTION_SEVERITY.get(emotion, 0) >= 2:
        _trace(state, f"planner: llm choice rejected for {emotion} — rule-based {tool} (template)")
    else:
        tool = choice.tool
        _trace(state, f"planner: llm chose {tool} ({choice.confidence:.2f}) — {choice.rationale}")
        rejected = check_message(choice.message)
        if rejected:
            _trace(state, f"guard: llm message rejected ({rejected}) — {tool} template")
        else:
            state.pending_message = choice.message.strip()

    state.routing_decision = tool
    return state


# ---------------------------------------------------------------------------
# Tool nodes — deliver the planner's message, or the tool's template
# ---------------------------------------------------------------------------

def _tool_node(tool: str):
    def node(state: AgentState) -> AgentState:
        state.message_source = "llm" if state.pending_message else "template"
        state.agent_response = state.pending_message or template_message(tool)
        state.pending_message = ""
        state.last_intervention = tool
        state.last_message_emotion = state.current_frame.dominant_emotion
        state.intervention_count += 1
        state.last_llm_at = _now()
        return state
    node.__name__ = f"{tool}_node"
    return node


TOOL_NODES = {tool: _tool_node(tool) for tool in _ROTATION}


def escalation_node(state: AgentState) -> AgentState:
    """Static crisis resources. Marks the session escalated (sticky, no LLM)."""
    state.agent_response = escalation_response()
    state.message_source = "safety"
    state.escalated = True
    state.last_intervention = "escalation"
    return state


def check_in_node(state: AgentState) -> AgentState:
    """Static gentle check-in after sustained incongruence. Not a crisis message."""
    state.agent_response = check_in_response()
    state.message_source = "template"
    state.last_intervention = "incongruence_check_in"
    state.consecutive_high_incongruence = 0   # start a new streak
    state.last_llm_at = _now()                # keep the check-in on screen for the interval
    return state


def idle_node(state: AgentState) -> AgentState:
    """No new message: post-cap notice, else keep the last message, else startup text."""
    if state.routing_decision == "capped":
        state.agent_response, state.message_source = CAP_MESSAGE, "template"
    elif not state.agent_response:
        state.agent_response, state.message_source = IDLE_MESSAGE, "template"
    return state


def memory_writer(state: AgentState) -> AgentState:
    """Persist the current frame to the capped session timeline."""
    if state.current_frame:
        state.session_history = (state.session_history + [state.current_frame])[-SESSION_HISTORY_MAX:]
    return state
