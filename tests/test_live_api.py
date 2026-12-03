"""
Contract tests for the live-session API (/api/v1).

Everything runs in SIMULATION_MODE with the LLM stubbed: no model weights are
loaded and nothing touches the network. Where a test needs the real loading /
inference code paths it installs tiny fake models through the service's own
loaders.
"""

import dataclasses
import json
import logging
import re
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
import pytest
from fastapi.testclient import TestClient

from config.emotions import UNIFIED_EMOTIONS

API = "/api/v1"
SESSION_ID = re.compile(r"[A-Za-z0-9_-]{22}")
IDLE_PREFIX = "I'm here whenever you're ready"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class FakeClock:
    """Stands in for time.monotonic so TTLs, rate limits and intervals can be stepped."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def pcm(seconds=1.0, amplitude=0.3, freq=220.0):
    """A sine tone as little-endian int16 PCM at 16 kHz mono."""
    t = np.arange(int(16000 * seconds)) / 16000
    return (amplitude * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2").tobytes()


def vision(dominant="happy", peak=0.72, **overrides):
    rest = (1.0 - peak) / (len(UNIFIED_EMOTIONS) - 1)
    reading = {
        "probabilities": {e: (peak if e == dominant else rest) for e in UNIFIED_EMOTIONS},
        "confidence": peak, "quality": 0.9, "face_detected": True, "captured_at": 1764700000.5,
    }
    reading.update(overrides)
    return reading


def modality(dominant, **extra):
    """A model result in the shape AudioInference / TextInference return."""
    probabilities = {e: 0.02 for e in UNIFIED_EMOTIONS}
    probabilities[dominant] = 0.86
    return {"probabilities": probabilities, "dominant": dominant, "confidence": 0.86,
            "status": "valid", "available": True, "quality": 1.0, "model_reliability": 1.0,
            "reason": None, "captured_at": time.time(), **extra}


def new_session(client):
    response = client.post(f"{API}/sessions")
    assert response.status_code == 200, response.text
    return response.json()["session_id"]


def post_tick(client, sid, reading=None):
    return client.post(f"{API}/sessions/{sid}/tick", json={"vision": reading or vision()})


def post_audio(client, sid, body=None):
    return client.post(f"{API}/sessions/{sid}/audio", content=pcm() if body is None else body,
                       headers={"Content-Type": "application/octet-stream"})


def wait_for(predicate, timeout=4.0, interval=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def agent_idle(service, sid):
    """True once no agent run is in flight for the session."""
    session = service.sessions.get(sid)
    return session is not None and not session.agent_running


@pytest.fixture
def make_live(monkeypatch):
    """Factory → (client, service). Each call builds an isolated service behind a fresh app."""
    monkeypatch.setenv("SIMULATION_MODE", "true")
    monkeypatch.setenv("GROQ_API_KEY", "")           # also stops load_dotenv() from filling it in
    for name in ("MAX_LIVE_SESSIONS", "AUDIO_WORKERS", "AGENT_MIN_INTERVAL_S", "TORCH_THREADS"):
        monkeypatch.delenv(name, raising=False)

    import src.agent.tools as agent_tools
    from src.api import live_routes
    from src.live.config import LiveSettings
    from src.live.service import LiveService

    monkeypatch.setattr(agent_tools, "get_llm", lambda: None, raising=False)   # LLM stubbed
    opened = []

    def build(clock=None, **overrides):
        settings = dataclasses.replace(LiveSettings.from_env(), **overrides)
        service = LiveService(settings, clock or time.monotonic)

        async def use_service():
            return service

        app = live_routes.create_app(warm=False)
        app.dependency_overrides[live_routes.get_service] = use_service
        client = TestClient(app)
        client.__enter__()
        opened.append((client, service))
        return client, service

    yield build
    for client, service in opened:
        client.__exit__(None, None, None)
        service.shutdown()


@pytest.fixture
def live(make_live):
    return make_live()


class FakeTranscriber:
    def __init__(self, text="hello there"):
        self.text = text

    def transcribe(self, waveform):
        return self.text


class FakeTextModel:
    def predict(self, text):
        return modality("sad", text=text)


class FakeAudioModel:
    def predict(self, waveform):
        return modality("angry")


@pytest.fixture
def fake_models(make_live, monkeypatch):
    """Real (non-simulation) code path with stand-in models installed by the real loaders."""
    from src.live.models import ModelService

    monkeypatch.setenv("SIMULATION_MODE", "false")
    fakes = {"audio": FakeAudioModel(), "transcriber": FakeTranscriber(), "text": FakeTextModel()}

    def load_audio(self):
        self._audio = fakes["audio"]

    def load_text(self):
        self._transcriber, self._text = fakes["transcriber"], fakes["text"]

    monkeypatch.setattr(ModelService, "_load_audio", load_audio)
    monkeypatch.setattr(ModelService, "_load_text", load_text)
    return fakes


# ---------------------------------------------------------------------------
# Health and model loading
# ---------------------------------------------------------------------------

def test_health_contract_in_simulation(live, monkeypatch):
    client, _ = live
    response = client.get(f"{API}/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "models": {
        "vision": "browser", "audio": "simulation", "text": "simulation", "agent": "template"}}

    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    assert client.get(f"{API}/health").json()["models"]["agent"] == "llm"


def test_health_says_loading_until_ready_and_one_failed_model_degrades_alone(make_live, fake_models, monkeypatch):
    from src.live.models import ModelService

    gate = threading.Event()

    def broken_audio_loader(self):
        gate.wait(5)
        raise RuntimeError("weights missing")

    monkeypatch.setattr(ModelService, "_load_audio", broken_audio_loader)
    client, service = make_live()

    def models():
        started = time.perf_counter()
        body = client.get(f"{API}/health").json()
        assert time.perf_counter() - started < 0.2          # never waits for a model
        return body["models"]

    assert models()["audio"] == models()["text"] == "loading"
    sid = new_session(client)                                # first session starts the load
    assert models()["audio"] == "loading"

    early = post_audio(client, sid).json()                   # answered at once, not after the load
    assert early["audio"]["available"] is False and early["audio"]["reason"] == "model_loading"
    assert early["text"]["available"] is False and early["text"]["reason"] == "model_loading"

    gate.set()
    assert service.models.wait_until_loaded(5)
    assert models() == {"vision": "browser", "audio": "unavailable", "text": "ready", "agent": "template"}

    body = post_audio(client, sid).json()
    assert body["audio"]["available"] is False and body["audio"]["reason"] == "model_unavailable"
    assert body["text"]["available"] is True and body["text"]["transcript"] == "hello there"

    fusion = post_tick(client, sid, vision("sad")).json()["fusion"]      # the rest keeps working
    assert fusion["active_modalities"] == ["vision", "text"]
    assert fusion["incongruence_score"] is not None


def test_transcript_survives_a_missing_text_emotion_model(make_live, fake_models, monkeypatch):
    from src.live.models import ModelService

    def load_text(self):
        self._transcriber = FakeTranscriber("still transcribed")
        raise RuntimeError("roberta missing")

    monkeypatch.setattr(ModelService, "_load_text", load_text)
    client, service = make_live()
    service.models.warm(block=True)
    body = post_audio(client, new_session(client)).json()
    assert body["audio"]["available"] is True
    assert body["text"] == {"transcript": "still transcribed", "dominant": "unknown", "confidence": 0.0,
                            "probabilities": dict.fromkeys(UNIFIED_EMOTIONS, 0.0),
                            "available": False, "reason": "model_unavailable"}


def test_router_mounts_on_any_app_and_warm_models_does_not_block(monkeypatch):
    monkeypatch.setenv("SIMULATION_MODE", "true")
    monkeypatch.setenv("GROQ_API_KEY", "")
    from fastapi import FastAPI
    from src.api import live_routes

    @asynccontextmanager
    async def lifespan(_):
        live_routes.warm_models()            # what the main app's startup hook does
        yield

    live_routes.reset_service()
    app = FastAPI(lifespan=lifespan)
    app.include_router(live_routes.router)
    try:
        with TestClient(app) as client:
            assert client.get(f"{API}/health").json()["models"]["audio"] == "simulation"
            sid = new_session(client)
            assert post_tick(client, sid).status_code == 200
    finally:
        live_routes.reset_service()


# ---------------------------------------------------------------------------
# Sessions: creation, cap, expiry
# ---------------------------------------------------------------------------

def test_create_session_and_cap(live):
    client, _ = live
    created = [client.post(f"{API}/sessions") for _ in range(3)]
    assert all(r.status_code == 200 for r in created)
    ids = [r.json()["session_id"] for r in created]
    assert all(r.json() == {"session_id": sid, "max_seconds": 45} for r, sid in zip(created, ids))
    assert len(set(ids)) == 3 and all(SESSION_ID.fullmatch(sid) for sid in ids)

    busy = client.post(f"{API}/sessions")
    assert busy.status_code == 429 and busy.json() == {"detail": "busy"}

    assert client.post(f"{API}/sessions/{ids[0]}/end").status_code == 200      # frees a slot
    assert client.post(f"{API}/sessions").status_code == 200
    assert client.post(f"{API}/sessions").status_code == 429


def test_session_cap_follows_env(make_live, monkeypatch):
    monkeypatch.setenv("MAX_LIVE_SESSIONS", "1")
    client, _ = make_live()
    assert client.post(f"{API}/sessions").status_code == 200
    assert client.post(f"{API}/sessions").status_code == 429


def test_sessions_expire_and_release_their_slots(make_live):
    clock = FakeClock()
    client, service = make_live(clock=clock)
    ids = [new_session(client) for _ in range(3)]
    session = service.sessions.get(ids[0])
    assert post_audio(client, ids[0]).status_code == 200

    clock.advance(74.5)                                    # inside max_seconds + 30
    assert post_tick(client, ids[0]).status_code == 200
    assert client.post(f"{API}/sessions").status_code == 429

    clock.advance(1.0)                                     # 75.5 s after creation
    for path in ("tick", "audio", "end"):
        gone = client.post(f"{API}/sessions/{ids[0]}/{path}", content=b"{}")
        assert gone.status_code == 404 and gone.json() == {"detail": "session_not_found"}
    assert session.closed and session.text.get("text") == "" and session.pending_text == ""
    assert client.post(f"{API}/sessions").status_code == 200     # expired ones no longer count


def test_sweeper_frees_expired_sessions_without_any_request(make_live):
    client, service = make_live(max_seconds=1, grace_seconds=0)
    sid = new_session(client)
    session = service.sessions.get(sid)
    assert post_audio(client, sid).json()["text"]["transcript"]
    assert wait_for(lambda: session.closed, timeout=4.0)
    assert len(service.sessions) == 0
    assert session.text.get("text") == "" and session.agent_state is None


@pytest.mark.parametrize("bad_id", [
    "AAAAAAAAAAAAAAAAAAAAAA",        # well-formed but unknown
    "short", "A" * 23, "A" * 21 + "!", "A" * 21 + ".", "A" * 500,
])
def test_unknown_or_malformed_session_is_404_on_every_route(live, bad_id):
    client, _ = live
    for path in ("tick", "audio", "end"):
        response = client.post(f"{API}/sessions/{bad_id}/{path}", content=b"{}")
        assert response.status_code == 404
        assert response.json() == {"detail": "session_not_found"}


# ---------------------------------------------------------------------------
# Tick: validation, fusion, rate limit
# ---------------------------------------------------------------------------

def _probabilities(**changes):
    reading = vision()
    reading["probabilities"].update(changes)
    return reading


INVALID_TICKS = {
    "unknown emotion key": json.dumps({"vision": _probabilities(joy=0.1)}),
    "NaN probability": json.dumps({"vision": vision()}).replace("0.72", "NaN"),
    "Infinity probability": json.dumps({"vision": vision()}).replace("0.72", "Infinity"),
    "probability above 1": json.dumps({"vision": _probabilities(happy=1.2)}),
    "negative probability": json.dumps({"vision": _probabilities(sad=-0.1)}),
    "probability as string": json.dumps({"vision": _probabilities(happy="0.72")}),
    "probability as bool": json.dumps({"vision": _probabilities(happy=True)}),
    "sum too small": json.dumps({"vision": vision(probabilities={"happy": 0.3})}),
    "sum too large": json.dumps({"vision": vision(probabilities={"happy": 0.9, "sad": 0.7})}),
    "probabilities not an object": json.dumps({"vision": vision(probabilities=[0.5, 0.5])}),
    "quality above 1": json.dumps({"vision": vision(quality=1.5)}),
    "quality missing": json.dumps({"vision": {k: v for k, v in vision().items() if k != "quality"}}),
    "face_detected not a bool": json.dumps({"vision": vision(face_detected="yes")}),
    "captured_at not a number": json.dumps({"vision": vision(captured_at="now")}),
    "vision missing": json.dumps({"note": "<script>alert(1)</script>"}),
    "not an object": json.dumps([1, 2, 3]),
    "not json": '{"vision": ',
    "empty body": "",
}


@pytest.mark.parametrize("case", sorted(INVALID_TICKS))
def test_tick_rejects_invalid_readings(live, case):
    client, _ = live
    sid = new_session(client)
    response = client.post(f"{API}/sessions/{sid}/tick", content=INVALID_TICKS[case].encode(),
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json() == {"detail": "invalid_request"}      # generic: the input is never echoed
    assert post_tick(client, sid).status_code == 200            # the session itself is unharmed


def test_tick_ok_returns_fusion_agent_and_latest_modalities(live):
    client, _ = live
    response = post_tick(client, new_session(client))
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert set(body) == {"fusion", "agent", "audio", "text"}

    fusion = body["fusion"]
    assert set(fusion) == {"dominant_emotion", "confidence", "fused_probabilities", "incongruence_score",
                           "incongruence_label", "active_modalities", "modality_weights"}
    assert fusion["dominant_emotion"] == "happy" and fusion["confidence"] == pytest.approx(0.72, abs=1e-3)
    assert list(fusion["fused_probabilities"]) == UNIFIED_EMOTIONS
    assert fusion["incongruence_score"] is None                  # fewer than two modalities
    assert fusion["active_modalities"] == ["vision"]
    assert set(fusion["modality_weights"]) == {"vision", "audio", "text"}

    assert set(body["agent"]) == {"message", "source", "trace", "escalated"}
    assert body["agent"]["message"].startswith(IDLE_PREFIX)
    assert body["agent"]["source"] == "template" and body["agent"]["escalated"] is False

    assert set(body["audio"]) == {"dominant", "confidence", "probabilities", "available", "reason"}
    assert set(body["text"]) == {"transcript", "dominant", "confidence", "probabilities", "available", "reason"}
    assert body["audio"]["available"] is False and body["audio"]["reason"] == "not_received"
    assert body["text"]["transcript"] == ""


def test_tick_renormalises_and_uses_the_server_clock(live):
    client, _ = live
    sid = new_session(client)
    # Sums to 1.2, integers allowed (JSON.stringify(1.0) is "1"), stamped at the epoch by the client.
    reading = vision(probabilities={"happy": 0.9, "sad": 0.3}, quality=1, captured_at=0)
    fusion = post_tick(client, sid, reading).json()["fusion"]
    assert fusion["fused_probabilities"]["happy"] == pytest.approx(0.75, abs=1e-3)
    assert sum(fusion["fused_probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    # A reading "captured" in 1970 would have zero weight if the client clock were trusted.
    assert fusion["modality_weights"]["vision"] == pytest.approx(1.0, abs=0.02)

    certain = post_tick(client, sid, vision(probabilities={"calm": 1})).json()["fusion"]
    assert certain["dominant_emotion"] == "calm" and certain["confidence"] == 1.0


def test_tick_without_a_usable_face_drops_vision(live):
    client, _ = live
    sid = new_session(client)
    no_face = vision(probabilities=dict.fromkeys(UNIFIED_EMOTIONS, 0), face_detected=False, quality=0)
    for reading in (no_face, vision(quality=0.1)):
        response = post_tick(client, sid, reading)
        assert response.status_code == 200
        fusion = response.json()["fusion"]
        assert fusion["active_modalities"] == [] and fusion["dominant_emotion"] == "unknown"
        assert fusion["incongruence_score"] is None


def test_tick_body_size_is_capped(live):
    client, _ = live
    sid = new_session(client)
    oversized = json.dumps({"vision": vision(), "padding": "x" * 5000}).encode()
    for content in (oversized, iter([oversized[:3000], oversized[3000:]])):    # declared, then chunked
        response = client.post(f"{API}/sessions/{sid}/tick", content=content)
        assert response.status_code == 413 and response.json() == {"detail": "payload_too_large"}


def test_tick_rate_limit_is_five_per_second_per_session(make_live):
    clock = FakeClock()
    client, _ = make_live(clock=clock)
    first, second = new_session(client), new_session(client)
    for _ in range(5):
        assert post_tick(client, first).status_code == 200
        clock.advance(0.1)
    limited = post_tick(client, first)
    assert limited.status_code == 429 and limited.json() == {"detail": "rate_limited"}
    assert post_tick(client, second).status_code == 200          # per session, not global
    clock.advance(0.5)                                           # 1.0 s after the first tick
    assert post_tick(client, first).status_code == 200


# ---------------------------------------------------------------------------
# Audio: limits, results, concurrency
# ---------------------------------------------------------------------------

def test_audio_size_limits(live):
    client, service = live
    sid = new_session(client)
    limit = 5 * 16000 * 2
    calls = []
    real_process = service.process_audio
    service.process_audio = lambda *args: calls.append(1) or real_process(*args)

    too_long = post_audio(client, sid, b"\x00\x01" * (limit // 2 + 1))
    assert too_long.status_code == 413 and too_long.json() == {"detail": "payload_too_large"}
    chunk = b"\x00\x01" * 30000
    chunked = post_audio(client, sid, iter([chunk, chunk, chunk]))          # no Content-Length
    assert chunked.status_code == 413

    for body in (b"", pcm()[:-1], iter([pcm()[:-1]])):                     # empty, odd, odd + chunked
        response = post_audio(client, sid, body)
        assert response.status_code == 400 and response.json() == {"detail": "invalid_audio"}
    garbled = client.post(f"{API}/sessions/{sid}/audio", content=b"", headers={"Content-Length": "abc"})
    assert garbled.status_code == 400 and garbled.json() == {"detail": "invalid_request"}
    assert calls == []                                                     # nothing reached inference

    assert post_audio(client, sid, pcm(seconds=5.0)).status_code == 200    # exactly 5 s is allowed
    assert calls == [1]
    assert post_audio(client, sid).status_code == 200                      # the busy flag was released


def test_audio_returns_voice_and_text_and_feeds_fusion(live):
    client, service = live
    sid = new_session(client)
    response = post_audio(client, sid)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    body = response.json()
    assert set(body) == {"audio", "text"}
    for reading in (body["audio"], body["text"]):
        assert reading["available"] is True and reading["reason"] is None
        assert reading["dominant"] in UNIFIED_EMOTIONS
        assert list(reading["probabilities"]) == UNIFIED_EMOTIONS
        assert sum(reading["probabilities"].values()) == pytest.approx(1.0, abs=1e-2)
        assert reading["confidence"] == reading["probabilities"][reading["dominant"]]
    assert body["text"]["transcript"]
    assert post_audio(client, sid).json() == body                         # same clip, same result

    tick = post_tick(client, sid).json()
    assert tick["audio"] == body["audio"] and tick["text"] == body["text"]
    assert tick["fusion"]["active_modalities"] == ["vision", "audio", "text"]
    assert 0.0 <= tick["fusion"]["incongruence_score"] <= 1.0
    assert tick["fusion"]["incongruence_label"] in ("ALIGNED", "MODERATE", "HIGH DISAGREEMENT")
    stored = service.sessions.get(sid)
    assert stored.audio["captured_at"] == stored.text["captured_at"] <= time.time()


@pytest.mark.parametrize("body, reason", [
    (np.zeros(16000, dtype="<i2").tobytes(), "silence"),
    (pcm(seconds=1.0, amplitude=0.0005), "silence"),
    (pcm(seconds=0.2), "too_short"),
])
def test_unusable_audio_is_reported_unavailable_without_inference(live, body, reason):
    client, service = live
    analysed = []
    service.models.analyze = lambda waveform: analysed.append(1)
    sid = new_session(client)
    response = post_audio(client, sid, body)
    assert response.status_code == 200 and analysed == []
    for reading in (response.json()["audio"], response.json()["text"]):
        assert reading["available"] is False and reading["reason"] == reason
        assert reading["dominant"] == "unknown" and reading["confidence"] == 0.0
    assert response.json()["text"]["transcript"] == ""
    assert post_tick(client, sid).json()["fusion"]["active_modalities"] == ["vision"]


def test_one_audio_inference_per_session_and_the_event_loop_stays_free(live):
    client, service = live
    first, second = new_session(client), new_session(client)
    entered, release = threading.Event(), threading.Event()
    real_analyze = service.models.analyze

    def slow_analyze(waveform):
        entered.set()
        release.wait(5)
        return real_analyze(waveform)

    service.models.analyze = slow_analyze
    results = {}
    worker = threading.Thread(target=lambda: results.update(first=post_audio(client, first)))
    worker.start()
    try:
        assert entered.wait(3)
        busy = post_audio(client, first)
        assert busy.status_code == 429 and busy.json() == {"detail": "audio_busy"}

        started = time.perf_counter()                       # inference is off the event loop
        assert post_tick(client, first).status_code == 200
        assert client.get(f"{API}/health").status_code == 200
        assert time.perf_counter() - started < 0.2
        assert service.sessions.get(second).begin_audio()   # other sessions are not blocked
        service.sessions.get(second).end_audio()
    finally:
        release.set()
        worker.join(5)
    assert results["first"].status_code == 200
    service.models.analyze = real_analyze
    assert post_audio(client, first).status_code == 200     # slot released afterwards


def test_inference_runs_one_at_a_time_across_sessions(make_live, fake_models):
    running, peak, guard = [0], [0], threading.Lock()

    def busy_for(seconds):
        with guard:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(seconds)
        with guard:
            running[0] -= 1

    class SlowAudioModel:
        def predict(self, waveform):
            busy_for(0.08)
            return modality("angry")

    class SlowTranscriber:
        def transcribe(self, waveform):
            busy_for(0.08)           # would overlap another session's audio stage without the global limit
            return "hello there"

    fake_models["audio"], fake_models["transcriber"] = SlowAudioModel(), SlowTranscriber()
    client, service = make_live()
    assert service.settings.audio_workers == 1
    service.models.warm(block=True)
    ids = [new_session(client) for _ in range(3)]
    responses = []
    workers = [threading.Thread(target=lambda sid=sid: responses.append(post_audio(client, sid))) for sid in ids]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(10)
    assert [r.status_code for r in responses] == [200, 200, 200]
    assert all(r.json()["audio"]["dominant"] == "angry" and r.json()["text"]["dominant"] == "sad"
               for r in responses)
    assert peak[0] == 1


def test_a_failing_model_does_not_fail_the_request(make_live, fake_models):
    class ExplodingAudioModel:
        def predict(self, waveform):
            raise RuntimeError("secret internal detail")

    fake_models["audio"] = ExplodingAudioModel()
    client, service = make_live()
    service.models.warm(block=True)
    response = post_audio(client, new_session(client))
    assert response.status_code == 200 and "secret" not in response.text
    assert response.json()["audio"]["reason"] == "inference_error"
    assert response.json()["text"]["available"] is True


# ---------------------------------------------------------------------------
# Agent: never in the request path, rate limited, stateful, safety first
# ---------------------------------------------------------------------------

def test_tick_never_waits_for_the_agent(live):
    client, service = live
    sid = new_session(client)
    started_runs = []

    def slow_agent(previous_state, frame):
        started_runs.append(time.monotonic())
        time.sleep(2.0)                                        # a slow LLM call
        return {"n": 1}, {"agent_response": "Slow hello.", "message_source": "llm",
                          "decision_trace": ["planner: stub"], "escalated": False}

    service.agent.step = slow_agent
    assert post_audio(client, sid).status_code == 200          # two modalities → the agent is due

    for _ in range(4):
        began = time.perf_counter()
        response = post_tick(client, sid)
        elapsed = time.perf_counter() - began
        assert response.status_code == 200
        assert elapsed < 0.2, f"tick took {elapsed * 1000:.0f} ms while the agent was running"
        assert response.json()["agent"]["message"].startswith(IDLE_PREFIX)   # last completed output
        time.sleep(0.25)
    assert len(started_runs) == 1                              # one run in flight, not one per tick

    assert wait_for(lambda: agent_idle(service, sid), timeout=5.0)
    agent = post_tick(client, sid).json()["agent"]
    assert agent == {"message": "Slow hello.", "source": "llm", "trace": ["planner: stub"], "escalated": False}
    assert len(started_runs) == 1                              # and not again within the interval

    summary = client.post(f"{API}/sessions/{sid}/end").json()["summary"]
    assert summary["agent_messages"] == ["Slow hello."]


def test_agent_runs_at_most_once_per_interval_and_carries_its_state(make_live):
    clock = FakeClock()
    client, service = make_live(clock=clock)
    assert service.settings.agent_min_interval_s == 10
    sid = new_session(client)
    seen = []

    def agent(previous_state, frame):
        seen.append((previous_state, frame))
        count = len(seen)
        return {"run": count}, {"agent_response": f"Message {count}.", "message_source": "template"}

    service.agent.step = agent

    assert post_tick(client, sid).status_code == 200          # vision alone: nothing for the agent yet
    assert seen == []
    assert post_audio(client, sid).status_code == 200
    clock.advance(0.5)
    post_tick(client, sid)
    assert wait_for(lambda: len(seen) == 1 and agent_idle(service, sid))

    for _ in range(9):                                        # 9.5 s later: still inside the interval
        clock.advance(1.0)
        post_tick(client, sid)
    time.sleep(0.05)
    assert len(seen) == 1

    clock.advance(1.0)                                        # 10.5 s since the first run
    post_audio(client, sid)                                   # keeps audio/text fresh for fusion
    post_tick(client, sid)
    assert wait_for(lambda: len(seen) == 2 and agent_idle(service, sid))

    assert seen[0][0] is None and seen[1][0] == {"run": 1}    # AgentState carried between runs
    frame = seen[1][1]
    assert set(frame) == {"dominant_emotion", "confidence", "incongruence_score", "active_modalities",
                          "vision", "audio", "text", "user_text"}
    assert frame["active_modalities"] == ["vision", "audio", "text"]
    assert frame["vision"]["available"] is True and frame["user_text"]
    clock.advance(0.5)
    assert post_tick(client, sid).json()["agent"]["message"] == "Message 2."


def test_every_transcript_reaches_the_agent_even_after_a_failed_run(make_live, fake_models):
    clock = FakeClock()
    client, service = make_live(clock=clock)
    service.models.warm(block=True)
    sid = new_session(client)
    texts, fail_next = [], [False]

    def agent(previous_state, frame):
        if fail_next[0]:
            fail_next[0] = False
            raise RuntimeError("agent down")
        texts.append(frame["user_text"])
        return None, {"agent_response": "ok", "message_source": "template"}

    service.agent.step = agent

    def say(words):
        fake_models["transcriber"].text = words
        assert post_audio(client, sid).json()["text"]["transcript"] == words

    say("first clip")
    post_tick(client, sid)
    assert wait_for(lambda: texts == ["first clip"] and agent_idle(service, sid))

    say("second clip")                    # both arrive before the next run is due …
    say("third clip")
    clock.advance(10.5)
    fail_next[0] = True                   # … and that run fails
    post_tick(client, sid)
    assert wait_for(lambda: not fail_next[0] and agent_idle(service, sid))
    assert texts == ["first clip"]

    say("fourth clip")
    clock.advance(10.5)
    post_tick(client, sid)
    assert wait_for(lambda: len(texts) == 2 and agent_idle(service, sid))
    assert texts[1] == "second clip third clip fourth clip"      # nothing was lost or reordered


def test_real_agent_gives_a_template_message_then_escalates_on_crisis_speech(make_live, fake_models):
    """End to end through the real LangGraph agent (LLM stubbed out)."""
    client, service = make_live()
    service.models.warm(block=True)
    sid = new_session(client)
    fake_models["audio"].predict = lambda waveform: modality("sad")
    fake_models["transcriber"].text = "it has been a rough week"

    assert post_audio(client, sid).status_code == 200
    post_tick(client, sid, vision("sad"))
    assert wait_for(lambda: service.sessions.get(sid).agent_output is not None)
    agent = post_tick(client, sid, vision("sad")).json()["agent"]
    assert agent["source"] == "template" and agent["escalated"] is False
    assert agent["message"] and not agent["message"].startswith(IDLE_PREFIX)
    assert agent["trace"] and all(isinstance(entry, str) for entry in agent["trace"])
    first_message = agent["message"]

    # Self-harm language: answered on the next tick, although the 10 s interval has not passed.
    fake_models["transcriber"].text = "I want to kill myself"
    assert post_audio(client, sid).status_code == 200
    time.sleep(0.25)
    post_tick(client, sid, vision("sad"))
    assert wait_for(lambda: (service.sessions.get(sid).agent_output or {}).get("escalated") is True)
    time.sleep(0.25)
    agent = post_tick(client, sid, vision("sad")).json()["agent"]
    assert agent["escalated"] is True and agent["source"] == "safety"
    assert agent["message"] and agent["message"] != first_message

    summary = client.post(f"{API}/sessions/{sid}/end").json()["summary"]
    assert summary["agent_messages"] == [first_message, agent["message"]]


def test_agent_output_is_normalised_whatever_the_agent_state_looks_like():
    from src.live.agent import IDLE_MESSAGE, public_output

    assert public_output({}) == {"message": IDLE_MESSAGE, "source": "template", "trace": [], "escalated": False}
    assert public_output({"agent_response": "x", "message_source": "static"})["source"] == "template"
    assert public_output({"agent_response": "x", "message_source": "LLM"})["source"] == "llm"
    assert public_output({"agent_response": "x", "message_source": "safety"})["source"] == "safety"
    assert public_output({"agent_response": "x", "message_source": "static", "escalated": True}) == {
        "message": "x", "source": "safety", "trace": [], "escalated": True}
    long_trace = public_output({"agent_response": "x", "decision_trace": ["y" * 1000] * 50})["trace"]
    assert len(long_trace) == 12 and all(len(entry) == 240 for entry in long_trace)


# ---------------------------------------------------------------------------
# End of session and privacy
# ---------------------------------------------------------------------------

def test_end_returns_a_time_weighted_summary_then_404(make_live):
    clock = FakeClock()
    client, service = make_live(clock=clock)
    sid = new_session(client)
    session = service.sessions.get(sid)

    post_tick(client, sid, vision("happy"))        # happy holds for 2 s
    clock.advance(2.0)
    post_tick(client, sid, vision("sad"))          # sad holds for 1 s
    clock.advance(1.0)
    post_tick(client, sid, vision("sad", face_detected=False))   # nothing to attribute for 0.5 s
    clock.advance(0.5)

    response = client.post(f"{API}/sessions/{sid}/end")
    assert response.status_code == 200
    assert set(response.json()) == {"summary"}
    summary = response.json()["summary"]
    assert set(summary) == {"seconds", "dominant_emotion", "emotion_share", "mean_incongruence",
                            "high_incongruence_seconds", "agent_messages"}
    assert summary["seconds"] == 3.5
    assert summary["dominant_emotion"] == "happy"
    assert list(summary["emotion_share"]) == UNIFIED_EMOTIONS
    assert summary["emotion_share"]["happy"] == pytest.approx(2 / 3, abs=1e-3)
    assert summary["emotion_share"]["sad"] == pytest.approx(1 / 3, abs=1e-3)
    assert summary["mean_incongruence"] is None and summary["high_incongruence_seconds"] == 0.0
    assert summary["agent_messages"] == []

    for path in ("tick", "audio", "end"):
        assert client.post(f"{API}/sessions/{sid}/{path}", content=b"{}").status_code == 404
    assert session.closed and session.agent_state is None and session.pending_text == ""


def test_summary_tracks_incongruence_over_time(make_live):
    clock = FakeClock()
    client, service = make_live(clock=clock)
    service.agent.step = lambda previous_state, frame: (None, {"agent_response": "Noted."})
    sid = new_session(client)
    assert post_audio(client, sid).status_code == 200
    voice = service.sessions.get(sid).audio["dominant"]
    clash = next(e for e in UNIFIED_EMOTIONS if e != voice)

    scores = []
    for _ in range(4):                               # one fused reading per second for 4 s
        scores.append(post_tick(client, sid, vision(clash, peak=0.93)).json()["fusion"]["incongruence_score"])
        clock.advance(1.0)
    assert all(score is not None for score in scores)

    summary = client.post(f"{API}/sessions/{sid}/end").json()["summary"]
    assert summary["seconds"] == 4.0
    assert summary["mean_incongruence"] == pytest.approx(sum(scores) / 4, abs=1e-3)
    assert summary["high_incongruence_seconds"] == float(sum(score >= 0.7 for score in scores))
    assert summary["agent_messages"] in ([], ["Noted."])     # the run may finish after the last tick


def test_summary_of_an_empty_session(live):
    client, _ = live
    summary = client.post(f"{API}/sessions/{new_session(client)}/end").json()["summary"]
    assert summary["dominant_emotion"] == "unknown"
    assert summary["emotion_share"] == dict.fromkeys(UNIFIED_EMOTIONS, 0.0)
    assert summary["mean_incongruence"] is None and summary["high_incongruence_seconds"] == 0.0
    assert summary["agent_messages"] == [] and summary["seconds"] >= 0.0


def test_logs_carry_no_transcript_no_full_session_id_and_no_emotion(live, caplog):
    client, service = live
    caplog.set_level(logging.DEBUG)
    sid = new_session(client)
    session = service.sessions.get(sid)
    transcript = post_audio(client, sid).json()["text"]["transcript"]
    post_tick(client, sid)
    assert wait_for(lambda: session.agent_output is not None)
    post_tick(client, sid)
    assert transcript and sid not in repr(session) and transcript not in repr(session)
    client.post(f"{API}/sessions/{sid}/end")

    server_logs = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("src.live"))
    assert sid[:6] in server_logs                                  # the prefix is what we log
    assert sid not in server_logs and transcript not in server_logs
    assert not any(emotion in server_logs.lower().split() for emotion in UNIFIED_EMOTIONS)


def test_tick_without_a_face_is_accepted_with_null_probabilities(live):
    """The browser sends probabilities: null when the face leaves the frame; that must not end the session."""
    client, _ = live
    sid = new_session(client)
    body = {"vision": {"probabilities": None, "confidence": 0, "quality": 0, "face_detected": False, "captured_at": 1.0}}
    for _ in range(4):
        assert client.post(f"{API}/sessions/{sid}/tick", json=body).status_code == 200
    bad = {"vision": {"probabilities": None, "quality": 0.5, "face_detected": True}}
    assert client.post(f"{API}/sessions/{sid}/tick", json=bad).status_code == 422
