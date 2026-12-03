"""
src/live/agent.py
─────────────────
Runs the LangGraph WellnessAgent for live sessions without ever blocking a
request. A tick only *starts* a run, in a daemon thread, and always answers
with the last completed output, so no request waits on the LLM.

  • One run per session at a time; AgentState is carried between runs exactly
    as PipelineManager._agent_loop does.
  • At most one run per AGENT_MIN_INTERVAL_S per session. The single exception
    is self-harm language in a new transcript: that run starts on the next
    tick, because the agent answers it from a static safety message (no LLM).
  • Every transcript reaches the agent: text is buffered until a run takes it,
    and put back if that run fails.
  • The agent's fields are read with .get() defaults, so this keeps working
    when src/agent adds or renames optional state.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Tuple

from src.live.config import LiveSettings
from src.live.sessions import MAX_AGENT_MESSAGES, MAX_PENDING_TEXT_CHARS

if TYPE_CHECKING:
    from src.live.sessions import LiveSession

logger = logging.getLogger(__name__)

IDLE_MESSAGE = (
    "I'm here whenever you're ready. Look at the camera and say a few words — "
    "I'll start reading your signals automatically."
)
_TRACE_MAX_ITEMS = 12
_TRACE_MAX_CHARS = 240


def idle_output() -> dict:
    """What the API reports before the first agent run completes."""
    return {"message": IDLE_MESSAGE, "source": "template", "trace": [], "escalated": False}


def public_output(output: Mapping[str, Any]) -> dict:
    """Agent state → the contract's {message, source, trace, escalated}."""
    escalated = bool(output.get("escalated", False))
    raw_source = str(output.get("message_source") or output.get("agent_source")
                     or output.get("source") or "").lower()
    if escalated or raw_source == "safety":
        source = "safety"            # crisis resources: a deterministic gate, never the LLM
    elif raw_source == "llm":
        source = "llm"
    else:
        source = "template"          # pre-written text (tool template, check-in, cap, idle)
    trace = output.get("decision_trace") or []
    return {
        "message": str(output.get("agent_response") or IDLE_MESSAGE),
        "source": source,
        "trace": [str(entry)[:_TRACE_MAX_CHARS] for entry in list(trace)[:_TRACE_MAX_ITEMS]],
        "escalated": escalated,
    }


def _modality(result: Mapping[str, Any]) -> dict:
    """Same projection as PipelineManager._agent_modality."""
    return {
        "dominant": result.get("dominant", "unknown"),
        "confidence": result.get("confidence", 0.0),
        "probabilities": result.get("probabilities", {}),
        "available": result.get("available", False),
        "quality": result.get("quality", 0.0),
        "status": result.get("status", "unavailable"),
    }


def build_frame(fusion: Mapping[str, Any], vision: Mapping[str, Any], audio: Mapping[str, Any],
                text: Mapping[str, Any], user_text: str) -> dict:
    """Keyword arguments for src.agent.state.EmotionFrame."""
    return {
        "dominant_emotion": fusion.get("dominant_emotion", "unknown"),
        "confidence": fusion.get("confidence", 0.0),
        "incongruence_score": fusion.get("incongruence_score"),
        "active_modalities": list(fusion.get("active_modalities", [])),
        "vision": _modality(vision),
        "audio": _modality(audio),
        "text": _modality(text),
        "user_text": user_text,
    }


def run_wellness_agent(previous_state: Any, frame: dict) -> Tuple[Any, Mapping[str, Any]]:
    """One blocking agent step → (new AgentState, raw output). May call the LLM."""
    from src.agent.graph import wellness_agent
    from src.agent.state import AgentState, EmotionFrame

    # Seeding the first state with our idle text keeps the agent's idle path a no-op.
    state = previous_state if previous_state is not None else AgentState(agent_response=IDLE_MESSAGE)
    state.current_frame = EmotionFrame(**frame)
    output = wellness_agent.invoke(state.model_dump())
    return AgentState(**output), output


class AgentRunner:
    def __init__(self, settings: LiveSettings, clock: Callable[[], float] = time.monotonic):
        self._interval = settings.agent_min_interval_s
        self._clock = clock
        # Never more runs in flight than there can be sessions; a tick that finds
        # no free slot simply tries again on the next one (nothing queues up).
        self._slots = threading.BoundedSemaphore(settings.max_sessions)
        self.step: Callable[[Any, dict], Tuple[Any, Mapping[str, Any]]] = run_wellness_agent

    @staticmethod
    def is_crisis(text: str) -> bool:
        """True when the agent's own self-harm detector matches this transcript."""
        if not text:
            return False
        try:
            from src.agent import nodes
            detector = getattr(nodes, "is_crisis_text", None)
            return bool(detector and detector(text))
        except Exception:
            return False             # no fast path; the next scheduled run still sees the text

    def maybe_start(self, session: "LiveSession", fusion: Mapping[str, Any], vision: Mapping[str, Any],
                    audio: Mapping[str, Any], text: Mapping[str, Any]) -> bool:
        """
        Start a background run on the tick's fusion result and the modality
        results it was computed from, if one is due. Never blocks; True when a
        run was started.
        """
        now = self._clock()
        with session.lock:
            if session.closed or session.agent_running:
                return False
            due = now - session.agent_started_at >= self._interval
            # Unseen speech is handed over even when fusion has too little to go on:
            # the agent checks it for self-harm language before any other gate.
            worthwhile = fusion.get("status") == "valid" or bool(session.pending_text)
            if not (session.crisis_pending or (due and worthwhile)):
                return False
            if not self._slots.acquire(blocking=False):
                return False
            session.agent_running = True
            session.agent_started_at = now
            session.crisis_pending = False
            user_text, session.pending_text = session.pending_text, ""
            previous_state = session.agent_state
        frame = build_frame(fusion, vision, audio, text, user_text)
        try:
            threading.Thread(target=self._run, args=(session, previous_state, frame),
                             name="live-agent", daemon=True).start()
        except RuntimeError:                # no thread available: undo, a later tick retries
            self._abandon(session, user_text)
            self._slots.release()
            return False
        return True

    @staticmethod
    def _abandon(session: "LiveSession", user_text: str) -> None:
        """A run did not complete: hand its unseen speech to the next one."""
        with session.lock:
            if not session.closed:
                session.pending_text = f"{user_text} {session.pending_text}".strip()[-MAX_PENDING_TEXT_CHARS:]
            session.agent_running = False

    def _run(self, session: "LiveSession", previous_state: Any, frame: dict) -> None:
        started = time.perf_counter()
        try:
            state, output = self.step(previous_state, frame)
            public = public_output(output)
        except Exception as exc:
            # Type only: agent errors can echo the prompt, which contains speech.
            logger.warning("Live agent run failed sid=%s (%s)", session.id[:6], type(exc).__name__)
            self._abandon(session, frame["user_text"])
        else:
            with session.lock:
                if not session.closed:
                    session.agent_state = state
                    session.agent_output = public
                    message = public["message"]
                    if (message != IDLE_MESSAGE and len(session.agent_messages) < MAX_AGENT_MESSAGES
                            and (not session.agent_messages or session.agent_messages[-1] != message)):
                        session.agent_messages.append(message)
                session.agent_running = False
            logger.info("Live agent run sid=%s took %.0f ms", session.id[:6],
                        (time.perf_counter() - started) * 1000)
        finally:
            self._slots.release()
