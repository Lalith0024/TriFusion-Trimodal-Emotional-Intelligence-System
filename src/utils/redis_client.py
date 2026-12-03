"""
src/utils/redis_client.py
─────────────────────────
Redis client for session history persistence.

Used to store EmotionFrame snapshots per session_id so the
Session History dashboard page can display historical data
without re-running inference.

If Redis is unavailable (e.g., running dashboard without Docker),
all operations fall back to in-memory dict storage with a warning.
This ensures the dashboard never crashes due to missing Redis.
"""

import os
import re
import json
import time
import logging
import threading
from collections import OrderedDict, deque
from typing import List, Optional

logger = logging.getLogger(__name__)

_redis_client_cached = None
_redis_checked = False
# In-memory fallback: key -> (last_write_time, frames). Bounded three ways so
# a long-running process can never grow without limit.
_memory_store: "OrderedDict[str, tuple]" = OrderedDict()
_memory_lock = threading.Lock()
MEMORY_TTL_SECONDS = 24 * 3600
MEMORY_MAX_FRAMES_PER_SESSION = 3600   # one hour at one snapshot per second
MEMORY_MAX_SESSIONS = 200

_SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _key(session_id: str) -> Optional[str]:
    """Storage key, or None for an id that is not a plain token (never trust input)."""
    if not isinstance(session_id, str) or not _SESSION_ID_RE.fullmatch(session_id):
        return None
    return f"trifusion:session:{session_id}:frames"


def _prune_memory(now: float) -> None:
    """Drop expired sessions, then the oldest beyond the global cap. Lock held by caller."""
    for key in [k for k, (written, _) in _memory_store.items() if now - written > MEMORY_TTL_SECONDS]:
        del _memory_store[key]
    while len(_memory_store) > MEMORY_MAX_SESSIONS:
        _memory_store.popitem(last=False)

def _get_redis_client():
    """
    Attempt to create a Redis client with fast fallback caching.
    Returns None if Redis is unavailable.
    """
    global _redis_client_cached, _redis_checked
    if _redis_checked:
        return _redis_client_cached

    try:
        import redis
        url = os.getenv("REDIS_URL", "redis://localhost:6379")
        client = redis.from_url(url, decode_responses=True, socket_connect_timeout=0.2)
        client.ping()  # fast connectivity check
        _redis_client_cached = client
    except Exception as e:
        logger.info(f"Redis unavailable ({e}) — using high-performance in-memory fallback.")
        _redis_client_cached = None
    finally:
        _redis_checked = True

    return _redis_client_cached



def save_frame(session_id: str, frame_dict: dict, ttl_seconds: int = 3600) -> None:
    """
    Append an EmotionFrame dict to the session's Redis list.

    Args:
        session_id:   Unique session identifier.
        frame_dict:   Serialisable dict representation of EmotionFrame.
        ttl_seconds:  Key expiry — defaults to 1 hour.
    """
    key = _key(session_id)
    if key is None:
        return
    client = _get_redis_client()

    if client:
        try:
            client.rpush(key, json.dumps(frame_dict))
            client.expire(key, ttl_seconds)
            return
        except Exception as e:
            logger.error(f"Redis write failed: {e}")

    # In-memory fallback
    now = time.time()
    with _memory_lock:
        _, frames = _memory_store.pop(key, (now, deque(maxlen=MEMORY_MAX_FRAMES_PER_SESSION)))
        frames.append(frame_dict)
        _memory_store[key] = (now, frames)   # re-insert: most recently written last
        _prune_memory(now)


def get_frames(session_id: str) -> List[dict]:
    """
    Retrieve all stored EmotionFrame dicts for a session.

    Returns:
        List of frame dicts (may be empty if no session data exists).
    """
    key = _key(session_id)
    if key is None:
        return []
    client = _get_redis_client()

    if client:
        try:
            raw = client.lrange(key, 0, -1)
            return [json.loads(r) for r in raw]
        except Exception as e:
            logger.error(f"Redis read failed: {e}")

    now = time.time()
    with _memory_lock:
        _prune_memory(now)
        return list(_memory_store.get(key, (now, ()))[1])


def clear_session(session_id: str) -> None:
    """Delete all stored frames for a session."""
    key = _key(session_id)
    if key is None:
        return
    client = _get_redis_client()

    if client:
        try:
            client.delete(key)
            return
        except Exception as e:
            logger.error(f"Redis delete failed: {e}")

    with _memory_lock:
        _memory_store.pop(key, None)
