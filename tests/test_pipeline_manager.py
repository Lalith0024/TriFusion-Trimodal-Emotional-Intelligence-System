"""Session-level behaviour of PipelineManager that needs no model weights."""

import time

import numpy as np
import pytest

from src.pipeline import manager as manager_module
from src.pipeline.manager import PipelineManager


@pytest.fixture
def simulated(monkeypatch):
    monkeypatch.setattr(manager_module, "SIMULATION_MODE", True)
    monkeypatch.setattr(manager_module, "_live_sessions", 0)
    created = []

    def make():
        created.append(PipelineManager())
        return created[-1]

    yield make
    for pipeline in created:
        pipeline.stop()


def _tone_frame(freq=500.0, rate=48000, seconds=0.02):
    t = np.arange(int(rate * seconds)) / rate
    tone = (0.5 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    return np.stack([tone, tone], axis=1).reshape(1, -1)


def test_feed_audio_chunk_accepts_webrtc_frames_and_yields_16k_window(simulated):
    pipeline = simulated()
    assert pipeline.start()
    for _ in range(100):                                   # 2 s of 20 ms frames (500 Hz: phase-continuous)
        pipeline.feed_audio_chunk(_tone_frame(), sample_rate=48000, channels=2)

    window, seconds = pipeline._audio_window()
    assert seconds == pytest.approx(2.0)
    assert window.dtype == np.float32
    assert window.size == pipeline.SAMPLE_RATE * 3         # 3 s rolling window at 16 kHz
    recent = window[-16000:]
    spectrum = np.abs(np.fft.rfft(recent * np.hanning(recent.size)))
    assert abs(np.fft.rfftfreq(recent.size, 1 / 16000)[int(np.argmax(spectrum))] - 500.0) <= 2.0
    assert float(np.max(np.abs(window[:15000]))) < 1e-3    # first second is still empty


def test_sessions_are_isolated_and_capped(simulated, monkeypatch):
    monkeypatch.setenv("MAX_LIVE_SESSIONS", "2")
    first, second, third = simulated(), simulated(), simulated()
    assert first.start() and second.start()
    assert not third.start()                               # busy
    assert first.session_id != second.session_id

    second.stop()                                          # must not affect `first`
    assert first.running and not second.running
    assert third.start()                                   # slot was released
    first.stop(); first.stop()                             # idempotent release
    assert manager_module._live_sessions == 1


def test_idle_session_releases_its_slot(simulated, monkeypatch):
    monkeypatch.setenv("LIVE_IDLE_TIMEOUT_S", "0.2")
    pipeline = simulated()
    assert pipeline.start()
    deadline = time.time() + 3
    while pipeline.running and time.time() < deadline:
        time.sleep(0.05)
    assert not pipeline.running
    assert manager_module._live_sessions == 0


def test_get_latest_reuses_cached_checkpoint_report(simulated, monkeypatch):
    def fail():
        raise AssertionError("inspect_checkpoints must not run per poll")

    monkeypatch.setattr(manager_module, "inspect_checkpoints", fail)
    latest = simulated().get_latest()
    assert latest["checkpoint_report"] is manager_module._checkpoint_report
    assert "frame" not in latest
    assert latest["agent_trace"] is None and latest["agent_source"] is None


def test_agent_dispatch_is_rate_limited_but_follows_stable_emotion_changes(simulated, monkeypatch):
    import threading

    class StubFusion:
        emotion = "happy"

        def fuse(self, *_):
            return {"status": "valid", "available": False, "dominant_emotion": self.emotion,
                    "confidence": 0.9, "incongruence_score": 0.1, "active_modalities": ["vision"]}

    monkeypatch.setenv("AGENT_MIN_INTERVAL_S", "60")
    pipeline = simulated()
    pipeline.fusion_inf = fusion = StubFusion()
    dispatched = []
    monkeypatch.setattr(pipeline, "_put_latest", lambda q, item: item is not None and dispatched.append(item.dominant_emotion))
    stop = threading.Event()
    loop = threading.Thread(target=pipeline._fusion_loop, args=(stop,), daemon=True)
    loop.start()

    def tick(seconds):
        deadline = time.time() + seconds
        while time.time() < deadline:
            pipeline._publish("vision", {"dominant": "happy", "confidence": 0.9, "probabilities": {}})
            time.sleep(0.03)

    try:
        tick(0.6)
        assert dispatched == ["happy"]            # ~20 fusion ticks, one dispatch
        fusion.emotion = "sad"
        tick(1.0)
        assert dispatched == ["happy"]            # change not yet held for 2 s
        tick(1.6)
        assert dispatched == ["happy", "sad"]     # held ≥ 2 s → one more, then quiet
    finally:
        stop.set()
        loop.join(timeout=2)
