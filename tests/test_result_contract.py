import numpy as np

from src.pipeline.result_contract import audio_quality, normalize_audio


def test_integer_audio_is_normalized_before_quality_checks():
    waveform = np.array([0, 16384, -16384], dtype=np.int16)
    normalized = normalize_audio(waveform)
    assert normalized.dtype == np.float32
    assert np.max(np.abs(normalized)) <= 1.0


def test_silence_is_not_treated_as_an_emotion_signal():
    quality = audio_quality(np.zeros(16000, dtype=np.float32))
    assert quality["status"] == "silence"
    assert quality["quality"] == 0.0


def _dominant_hz(signal, rate):
    spectrum = np.abs(np.fft.rfft(signal * np.hanning(signal.size)))
    return float(np.fft.rfftfreq(signal.size, 1.0 / rate)[int(np.argmax(spectrum))])


def _webrtc_stereo_frame(freq=440.0, rate=48000, seconds=1.0):
    """Packed s16 stereo exactly as aiortc/PyAV hands it over: shape (1, N * 2)."""
    t = np.arange(int(rate * seconds)) / rate
    tone = (0.5 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    return np.stack([tone, tone], axis=1).reshape(1, -1)


def test_48k_stereo_interleaved_is_downmixed_and_resampled_to_16k():
    from src.pipeline.result_contract import to_mono_16k

    frame = _webrtc_stereo_frame()
    assert frame.shape == (1, 96000)
    mono = to_mono_16k(frame, sample_rate=48000, channels=2)

    assert mono.dtype == np.float32
    assert mono.size == 16000                       # 1/3 of the samples per channel
    assert abs(_dominant_hz(mono, 16000) - 440.0) <= 2.0
    assert 0.45 <= float(np.max(np.abs(mono[2000:-2000]))) <= 0.55   # amplitude preserved


def test_planar_stereo_and_16k_passthrough():
    from src.pipeline.result_contract import to_mono_16k

    left = np.full(480, 0.2, dtype=np.float32)
    right = np.full(480, 0.6, dtype=np.float32)
    mono = to_mono_16k(np.stack([left, right]), 48000, channels=2, planar=True, target_rate=48000)
    assert mono.shape == (480,) and np.allclose(mono, 0.4)

    same = to_mono_16k(np.ones(160, dtype=np.float32) * 0.1, 16000)
    assert same.shape == (160,) and np.allclose(same, 0.1)


def test_naive_16k_interpretation_would_be_wrong():
    """Guards the original bug: treating the packed frame as 16 kHz mono."""
    frame = _webrtc_stereo_frame()
    naive = frame[0].astype(np.float32) / 32768.0
    assert naive.size == 96000                      # 6 s of "16 kHz" audio for 1 s of sound
    assert abs(_dominant_hz(naive, 16000) - 440.0) > 100


def _bursts(rate=16000, seconds=3.0, noise=0.002, amp=0.05):
    """Syllable-like voiced bursts over a low noise floor."""
    rng = np.random.default_rng(0)
    t = np.arange(int(rate * seconds)) / rate
    envelope = (np.sin(2 * np.pi * 2.5 * t) > 0.2).astype(np.float32)
    voice = amp * envelope * np.sin(2 * np.pi * 180 * t) * (1 + 0.5 * np.sin(2 * np.pi * 360 * t))
    return (voice + rng.normal(0, noise, t.size)).astype(np.float32)


def test_speech_gate_keeps_quiet_speech_and_rejects_steady_noise():
    rng = np.random.default_rng(1)
    t = np.arange(48000) / 16000
    speech = audio_quality(_bursts())
    assert speech["status"] == "speech" and speech["voiced_ratio"] >= 0.1 and speech["quality"] >= 0.25
    quiet = audio_quality(_bursts(noise=0.0005, amp=0.006))      # rms ~0.003: old rule called it silence
    assert quiet["status"] == "speech"
    for steady in (np.zeros(48000), rng.normal(0, 0.002, 48000), rng.normal(0, 0.005, 48000),
                   0.05 * np.sin(2 * np.pi * 50 * t)):
        result = audio_quality(steady.astype(np.float32))
        assert result["status"] == "silence" and result["voiced_ratio"] == 0.0 and result["quality"] == 0.0


def test_speech_gate_ignores_a_single_click_and_keeps_all_keys():
    clip = np.random.default_rng(2).normal(0, 0.002, 48000).astype(np.float32)
    clip[24000:24160] = 0.5
    result = audio_quality(clip)
    assert result["status"] == "silence"
    assert set(result) == {"rms", "peak", "clipping_ratio", "silence_ratio", "voiced_ratio", "quality", "status"}
    assert set(audio_quality(np.zeros(0))) == set(result)


def test_reliability_comes_from_config_when_present(monkeypatch):
    from src.pipeline import model_status
    monkeypatch.setattr(model_status, "_model_config", lambda: {"audio": {"reliability": 0.42},
                                                               "text": {"reliability": "bad"}})
    assert model_status.configured_reliability("audio", 0.65) == 0.42
    assert model_status.configured_reliability("text", 0.75) == 0.75
    assert model_status.configured_reliability("vision", 1.0) == 1.0
