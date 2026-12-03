from src.utils import redis_client


def test_memory_persistence_returns_a_copy(monkeypatch):
    monkeypatch.setattr(redis_client, "_get_redis_client", lambda: None)
    redis_client.clear_session("test-session")
    redis_client.save_frame("test-session", {"value": 1})

    frames = redis_client.get_frames("test-session")
    frames.append({"value": 2})

    assert redis_client.get_frames("test-session") == [{"value": 1}]


def test_memory_fallback_is_bounded_and_expires(monkeypatch):
    monkeypatch.setattr(redis_client, "_get_redis_client", lambda: None)
    monkeypatch.setattr(redis_client, "MEMORY_MAX_FRAMES_PER_SESSION", 3)
    monkeypatch.setattr(redis_client, "MEMORY_MAX_SESSIONS", 2)
    monkeypatch.setattr(redis_client, "_memory_store", type(redis_client._memory_store)())

    for value in range(5):
        redis_client.save_frame("capped", {"value": value})
    assert [f["value"] for f in redis_client.get_frames("capped")] == [2, 3, 4]

    redis_client.save_frame("second", {"value": 1})
    redis_client.save_frame("third", {"value": 1})
    assert redis_client.get_frames("capped") == []          # oldest session evicted
    assert len(redis_client._memory_store) == 2

    monkeypatch.setattr(redis_client, "MEMORY_TTL_SECONDS", -1)
    assert redis_client.get_frames("third") == []           # expired
    assert len(redis_client._memory_store) == 0


def test_invalid_session_ids_are_rejected(monkeypatch):
    monkeypatch.setattr(redis_client, "_get_redis_client", lambda: None)
    redis_client.save_frame("bad id:*", {"value": 1})
    assert redis_client.get_frames("bad id:*") == []
    assert redis_client.get_frames("") == []
