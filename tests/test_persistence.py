from src.utils import redis_client


def test_memory_persistence_returns_a_copy(monkeypatch):
    monkeypatch.setattr(redis_client, "_get_redis_client", lambda: None)
    redis_client.clear_session("test-session")
    redis_client.save_frame("test-session", {"value": 1})

    frames = redis_client.get_frames("test-session")
    frames.append({"value": 2})

    assert redis_client.get_frames("test-session") == [{"value": 1}]
