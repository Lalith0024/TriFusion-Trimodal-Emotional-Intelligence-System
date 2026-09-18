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
