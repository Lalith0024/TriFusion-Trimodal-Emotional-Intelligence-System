"""
src/agent/guard.py
──────────────────
Deterministic output guard for LLM-written WellnessAgent messages (no extra LLM call).

check_message(text) returns None when the message may be shown, otherwise a short
reason code ("sensor_reference", "clinical_language", "contact_or_formatting",
"persona_or_promise", "empty", "too_long"). The planner then falls back to the
tool's pre-written template and records the reason in decision_trace.

All patterns live here, in one table. A false positive only costs a template
message; a false negative shows the user something the system prompt forbids.
"""

import re
from typing import Optional

MAX_MESSAGE_CHARS = 280

_I = re.IGNORECASE
_RULES = [
    # (a) Talking about the sensors or the analysis instead of to the person.
    ("sensor_reference", re.compile(
        r"\b(face|faces|facial|expressions?|camera|webcam|signals?|incongruen\w*|"
        r"tone\s+of\s+(your\s+)?voice|body\s+language)\b"
        r"|\byour\s+(voice|tone|words)\b"
        r"|\b(how|the\s+way)\s+(your|you)\s+(voice\s+)?sound"
        r"|\byou\s+(look|sound)(s|ed)?\b(?!\s+(around|at|for|back|up|out|inward|within)\b)", _I)),
    # (b) Clinical or diagnostic language.
    ("clinical_language", re.compile(
        r"\b(diagnos\w*|disorders?|depress\w*|medication\w*|medicine|prescri\w*|symptoms?)\b"
        r"|\byou\s+(may\s+|might\s+|probably\s+|clearly\s+)?(have|suffer\s+from)\s+(an?\s+)?"
        r"(anxiety|ptsd|adhd|ocd|bipolar|panic\s+attacks?|trauma)\b", _I)),
    # (c) URLs, phone numbers, emoji, markdown (the UIs render plain text).
    ("contact_or_formatting", re.compile(
        r"https?://|\bwww\.|\b[\w-]+\.(com|org|net|in|io|co|app)\b"
        r"|(?:\+?\d[\s().-]?){7,}"
        r"|[\U0001F000-\U0001FAFF☀-➿️‍]"
        r"|\*\*|__|`|\[[^\]]*\]\(|^\s*(#|[-*•]\s|\d+\.\s)", _I | re.MULTILINE)),
    # (d) Claiming to be human or a professional; promises or guarantees.
    ("persona_or_promise", re.compile(
        r"\b(I'?m|I\s+am|as)\s+(a\s+|an\s+|your\s+)?(real\s+)?(human|person|therapist|doctor|"
        r"counsel+or|psychologist|psychiatrist|nurse|professional)\b"
        r"|\bI\s+promise\b|\bguarantee\w*\b|\bI('ll|\s+will)\s+always\b"
        r"|\b(everything|it)('s|\s+is)?\s+(will\s+be|going\s+to\s+be)\s+(ok|okay|fine|alright|all\s+right)\b", _I)),
]


def check_message(text: str) -> Optional[str]:
    """Reason code when an LLM message must not be shown, else None."""
    message = (text or "").replace("’", "'").strip()
    if not message:
        return "empty"
    if len(message) > MAX_MESSAGE_CHARS:
        return "too_long"
    for reason, pattern in _RULES:
        if pattern.search(message):
            return reason
    return None
