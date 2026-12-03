"""
src/live/sessions.py
────────────────────
In-memory live sessions: a concurrency cap, a hard time-to-live, and the state
each session carries (latest audio/text results, tick rate limit, agent state,
summary counters).

A session lives at most ``max_seconds + grace_seconds`` after creation. Expired
sessions are dropped on the next store access and by a small sweeper thread
that only runs while sessions exist, so transcripts never outlive a session
even if no further request arrives.

Thread model: handlers run on the event loop, audio inference in worker
threads and the agent in its own thread. Every mutable session field is read
and written under ``session.lock``; the lock is only ever held for a few
assignments, never across inference or I/O.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional

from config.emotions import UNIFIED_EMOTIONS
from src.live.config import HIGH_INCONGRUENCE, MAX_TICK_GAP_S, LiveSettings
from src.pipeline.result_contract import unavailable_result

logger = logging.getLogger(__name__)

MAX_PENDING_TEXT_CHARS = 1000     # transcript not yet seen by the agent (the newest text is kept)
MAX_AGENT_MESSAGES = 20
_SWEEP_MAX_WAIT_S = 5.0


class SessionCapReached(Exception):
    """Every live slot is in use."""


class LiveSession:
    def __init__(self, session_id: str, created_at: float, expires_at: float, ticks_per_second: int):
        self.id = session_id
        self.created_at = created_at          # store clock (monotonic)
        self.expires_at = expires_at
        self.lock = threading.Lock()
        self.closed = False

        # Latest server-side modality results, as FusionInference.fuse() consumes them.
        self.audio: dict = unavailable_result("not_received")
        self.text: dict = unavailable_result("not_received", text="")
        self.audio_busy = False

        self._tick_times: Deque[float] = deque(maxlen=ticks_per_second)

        # WellnessAgent (see src/live/agent.py)
        self.agent_state: Any = None                  # AgentState carried between runs
        self.agent_running = False
        self.agent_started_at = float("-inf")
        self.agent_output: Optional[dict] = None      # last completed run, public shape
        self.agent_messages: List[str] = []
        self.pending_text = ""                        # transcript the agent has not seen yet
        self.crisis_pending = False

        # Summary counters: each tick's fusion result is credited until the next tick.
        self._last_tick_at: Optional[float] = None
        self._held_emotion: Optional[str] = None
        self._held_incongruence: Optional[float] = None
        self._emotion_seconds: Dict[str, float] = dict.fromkeys(UNIFIED_EMOTIONS, 0.0)
        self._incongruence_seconds = 0.0
        self._incongruence_sum = 0.0
        self._high_incongruence_seconds = 0.0

    def __repr__(self) -> str:        # never the transcript or results, even by accident
        return f"<LiveSession {self.id[:6]}…>"

    # --------------------------------------------------------- rate limit --

    def allow_tick(self, now: float) -> bool:
        """Sliding window: at most ``ticks_per_second`` accepted ticks in any one second."""
        with self.lock:
            window = self._tick_times
            if len(window) == window.maxlen and now - window[0] < 1.0:
                return False
            window.append(now)
            return True

    # -------------------------------------------------------------- audio --

    def begin_audio(self) -> bool:
        """Claim the single in-flight audio slot; False when one is already running."""
        with self.lock:
            if self.audio_busy:
                return False
            self.audio_busy = True
            return True

    def end_audio(self) -> None:
        with self.lock:
            self.audio_busy = False

    def store_audio(self, audio: dict, text: dict, transcript: str, crisis: bool) -> None:
        with self.lock:
            if self.closed:
                return
            self.audio, self.text = audio, text
            if transcript:
                self.pending_text = f"{self.pending_text} {transcript}".strip()[-MAX_PENDING_TEXT_CHARS:]
                self.crisis_pending = self.crisis_pending or crisis

    # ------------------------------------------------------------ summary --

    def _credit(self, now: float) -> None:
        """Attribute the time since the last tick to what fusion reported then (lock held)."""
        if self._last_tick_at is None:
            return
        elapsed = min(max(0.0, now - self._last_tick_at), MAX_TICK_GAP_S)
        if self._held_emotion in self._emotion_seconds:
            self._emotion_seconds[self._held_emotion] += elapsed
        if self._held_incongruence is not None:
            self._incongruence_seconds += elapsed
            self._incongruence_sum += self._held_incongruence * elapsed
            if self._held_incongruence >= HIGH_INCONGRUENCE:
                self._high_incongruence_seconds += elapsed

    def record_fusion(self, now: float, fusion: dict) -> None:
        with self.lock:
            self._credit(now)
            self._last_tick_at = now
            self._held_emotion = fusion.get("dominant_emotion") if fusion.get("available") else None
            self._held_incongruence = fusion.get("incongruence_score")

    def summary(self, now: float) -> dict:
        with self.lock:
            self._credit(now)
            self._last_tick_at = None
            total = sum(self._emotion_seconds.values())
            return {
                "seconds": round(max(0.0, now - self.created_at), 1),
                "dominant_emotion": (max(UNIFIED_EMOTIONS, key=self._emotion_seconds.get)
                                     if total > 0 else "unknown"),
                "emotion_share": {emotion: round(seconds / total, 4) if total > 0 else 0.0
                                  for emotion, seconds in self._emotion_seconds.items()},
                "mean_incongruence": (round(self._incongruence_sum / self._incongruence_seconds, 4)
                                      if self._incongruence_seconds > 0 else None),
                "high_incongruence_seconds": round(self._high_incongruence_seconds, 1),
                "agent_messages": list(self.agent_messages),
            }

    def close(self) -> None:
        """Drop everything derived from the user's speech. Idempotent."""
        with self.lock:
            self.closed = True
            self.audio = unavailable_result("session_closed")
            self.text = unavailable_result("session_closed", text="")
            self.pending_text = ""
            self.crisis_pending = False
            self.agent_state = None
            self.agent_output = None
            self.agent_messages = []


class SessionStore:
    def __init__(self, settings: LiveSettings, clock: Callable[[], float] = time.monotonic):
        self._settings = settings
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions: Dict[str, LiveSession] = {}
        self._sweeper: Optional[threading.Thread] = None
        self._wake = threading.Event()
        self._closed = False

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def create(self) -> LiveSession:
        """New session, or SessionCapReached when max_sessions are active."""
        now = self._clock()
        session = None
        with self._lock:
            expired = self._pop_expired(now)
            if len(self._sessions) < self._settings.max_sessions:
                session = LiveSession(secrets.token_urlsafe(16), now, now + self._settings.ttl_seconds,
                                      self._settings.ticks_per_second)
                self._sessions[session.id] = session
                self._ensure_sweeper()
        self._close_all(expired, "expired")
        if session is None:
            raise SessionCapReached()
        return session

    def get(self, session_id: str) -> Optional[LiveSession]:
        """The live session, or None when unknown or expired."""
        now = self._clock()
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or now < session.expires_at:
                return session
            del self._sessions[session_id]
        self._close_all([session], "expired")
        return None

    def pop(self, session_id: str) -> Optional[LiveSession]:
        """Remove and return a live session (the caller closes it); None when unknown or expired."""
        now = self._clock()
        with self._lock:
            session = self._sessions.pop(session_id, None)
        self._wake.set()
        if session is not None and now >= session.expires_at:
            self._close_all([session], "expired")
            return None
        return session

    def close(self) -> None:
        """Drop every session and stop the sweeper (application shutdown)."""
        with self._lock:
            self._closed = True
            sessions = list(self._sessions.values())
            self._sessions.clear()
        self._wake.set()
        self._close_all(sessions, "closed at shutdown")

    # ------------------------------------------------------------ cleanup --

    def _pop_expired(self, now: float) -> List[LiveSession]:
        """Remove expired sessions (lock held); the caller closes them outside the lock."""
        expired = [s for s in self._sessions.values() if now >= s.expires_at]
        for session in expired:
            del self._sessions[session.id]
        return expired

    @staticmethod
    def _close_all(sessions: List[LiveSession], why: str) -> None:
        for session in sessions:
            session.close()
            logger.info("Live session %s %s", session.id[:6], why)

    def _ensure_sweeper(self) -> None:
        """Start the sweeper if it is not running (lock held)."""
        if self._sweeper is None and not self._closed:
            self._sweeper = threading.Thread(target=self._sweep, name="live-session-sweeper", daemon=True)
            self._sweeper.start()

    def _sweep(self) -> None:
        """Free expired sessions without waiting for a request; exit once none are left."""
        while True:
            now = self._clock()
            with self._lock:
                expired = self._pop_expired(now)
                finished = self._closed or not self._sessions
                if finished:
                    self._sweeper = None
                else:
                    delay = min(s.expires_at for s in self._sessions.values()) - now
            self._close_all(expired, "expired")
            if finished:
                return
            self._wake.wait(min(max(delay, 0.05), _SWEEP_MAX_WAIT_S))
            self._wake.clear()
