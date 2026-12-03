"""FastAPI contract tests. Text model and LLM are stubbed — no model load, no network."""
import pytest
from fastapi.testclient import TestClient

import src.agent.tools as tools
import src.api.routes as routes
from src.api.main import app
from config.emotions import UNIFIED_EMOTIONS


class FakeTextInference:
    def predict(self, text):
        probs = {e: 0.0 for e in UNIFIED_EMOTIONS}
        probs["sad"] = 1.0
        return {"probabilities": probs, "dominant": "sad", "confidence": 0.9,
                "available": True, "status": "valid", "quality": 1.0}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(routes, "get_text_inference", lambda: FakeTextInference())
    monkeypatch.setattr(tools, "get_llm", lambda: None)
    routes._sessions.clear()
    return TestClient(app)


def test_health(client):
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/health").json()["status"] == "ok"


def test_analyze_text_intervenes_on_text_alone(client):
    r = client.post("/api/v1/analyze/text", json={"text": "I feel really down today"})
    assert r.status_code == 200
    body = r.json()
    assert body["emotion_analysis"]["dominant_emotion"] == "sad"
    assert body["intervention_type"] == "affirmation_generator"
    assert body["agent_response"] and body["escalated"] is False


def test_analyze_text_crisis_escalates_and_session_stays_escalated(client):
    r = client.post("/api/v1/analyze/text", json={"text": "I want to end it all", "session_id": "s1"})
    assert r.status_code == 200 and r.json()["escalated"] is True
    assert "988" in r.json()["agent_response"]
    again = client.post("/api/v1/analyze/text", json={"text": "never mind", "session_id": "s1"}).json()
    assert again["escalated"] is True
    other = client.post("/api/v1/analyze/text", json={"text": "never mind", "session_id": "s2"}).json()
    assert other["escalated"] is False
    assert all(s.current_frame is None and not s.session_history for s in routes._sessions.values())


@pytest.mark.parametrize("payload", [
    {"text": "x" * 2001},
    {"text": "hi", "session_id": "bad id!"},
    {"text": "hi", "session_id": "a" * 65},
    {},
])
def test_invalid_input_rejected(client, payload):
    assert client.post("/api/v1/analyze/text", json=payload).status_code == 422


def test_errors_are_generic(client, monkeypatch):
    def boom():
        raise RuntimeError("secret internal detail")
    monkeypatch.setattr(routes, "get_text_inference", boom)
    r = client.post("/api/v1/analyze/text", json={"text": "hello there"})
    assert r.status_code == 500 and "secret" not in r.text


def test_cors_is_allowlisted(client):
    ok = client.options("/api/v1/analyze/text", headers={
        "Origin": "http://localhost:8501", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:8501"
    bad = client.options("/api/v1/analyze/text", headers={
        "Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers
