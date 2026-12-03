"""
src/agent/tools.py
──────────────────
LLM access and message helpers for WellnessAgent.

  • plan_intervention() makes the ONLY LLM call in the agent: one structured
    request that returns the tool choice AND the message (InterventionChoice).
  • The Groq client is built once, lazily; with no GROQ_API_KEY no call is made.
  • Settings come from config.yaml `agent:` (model overridable via GROQ_MODEL).
  • template_message() is the per-tool fallback; escalation/check-in are static.
"""

import logging
import os
import re
import threading
import time
from collections import deque
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

from src.agent.prompts import (
    PLANNER_SYSTEM, PLANNER_CONTEXT, TEMPLATES, ESCALATION_MESSAGE, CHECK_IN_MESSAGE,
)

logger = logging.getLogger(__name__)

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "../../config/config.yaml")
with open(_CONFIG_PATH) as _f:
    CONFIG = yaml.safe_load(_f)
AGENT_CFG = CONFIG.get("agent", {})

ToolName = Literal[
    "breathing_exercise", "grounding_technique", "affirmation_generator",
    "cognitive_reframe", "music_recommendation", "positive_reinforcement",
]


class InterventionChoice(BaseModel):
    """Structured output of the single planner LLM call."""
    tool:       ToolName
    confidence: float = Field(ge=0.0, le=1.0)
    rationale:  str = Field(max_length=200)
    message:    str = Field(min_length=1, max_length=300)


_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f<>]")


def sanitize_transcript(text: str, max_chars: int = 500) -> str:
    """Strip control chars / tag delimiters and truncate before prompt use."""
    return _CONTROL_CHARS.sub(" ", text or "").strip()[:max_chars]


_llm = None
_llm_lock = threading.Lock()
_recent_calls: deque = deque()   # timestamps of LLM calls in the last minute (process-wide)


def get_llm():
    """Return the cached structured-output Groq client, or None when no key is set."""
    global _llm
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    with _llm_lock:
        if _llm is None:
            from langchain_groq import ChatGroq
            _llm = ChatGroq(
                groq_api_key=api_key,
                model_name=os.getenv("GROQ_MODEL") or AGENT_CFG.get("model", "openai/gpt-oss-20b"),
                max_tokens=AGENT_CFG.get("max_tokens", 400),
                reasoning_effort=AGENT_CFG.get("reasoning_effort") or None,
                temperature=AGENT_CFG.get("temperature", 0.4),
                request_timeout=AGENT_CFG.get("request_timeout_seconds", 4),
                max_retries=0,
            ).with_structured_output(InterventionChoice, method="json_schema")
        return _llm


def _within_global_budget() -> bool:
    """Process-wide sliding-window ceiling on LLM calls (cost guard)."""
    now = time.monotonic()
    with _llm_lock:
        while _recent_calls and now - _recent_calls[0] > 60:
            _recent_calls.popleft()
        if len(_recent_calls) >= AGENT_CFG.get("max_llm_calls_per_minute", 10):
            return False
        _recent_calls.append(now)
        return True


def plan_intervention(**context) -> Optional[InterventionChoice]:
    """
    One structured LLM call: pick a tool and write the message.
    Returns None (caller falls back to rules + template) when there is no key,
    the global budget is spent, the call fails, or the output is invalid.
    """
    llm = get_llm()
    if llm is None or not _within_global_budget():
        return None
    context["user_text"] = sanitize_transcript(context.get("user_text", "")) or "(no speech)"
    try:
        result = llm.invoke([
            ("system", PLANNER_SYSTEM),
            ("human", PLANNER_CONTEXT.format(**context)),
        ])
        return InterventionChoice.model_validate(result)
    except Exception as e:
        # Type only: exception text can echo the prompt (user speech).
        logger.warning("Planner LLM call failed (%s); using rule-based fallback", type(e).__name__)
        return None


def template_message(tool: str) -> str:
    """Short pre-written message for a tool (no LLM)."""
    return TEMPLATES.get(tool, TEMPLATES["affirmation_generator"])


def escalation_response() -> str:
    """Pre-written crisis resource message. Never calls the LLM."""
    return ESCALATION_MESSAGE


def check_in_response() -> str:
    """Pre-written gentle check-in for sustained incongruence. Never calls the LLM."""
    return CHECK_IN_MESSAGE
