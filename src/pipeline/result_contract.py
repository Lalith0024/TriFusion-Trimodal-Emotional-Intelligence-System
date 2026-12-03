"""Shared contracts for modality results and lightweight input quality."""

from __future__ import annotations

import time
from typing import Optional

import math

import numpy as np

from config.emotions import UNIFIED_EMOTIONS


def empty_probabilities() -> dict:
    return {emotion: 0.0 for emotion in UNIFIED_EMOTIONS}


def unavailable_result(reason: str, *, captured_at: Optional[float] = None, **extra) -> dict:
    now = time.time()
    result = {
        "probabilities": empty_probabilities(),
        "dominant": "unknown",
        "confidence": 0.0,
        "status": "unavailable",
        "available": False,
        "quality": 0.0,
        "reason": reason,
        "captured_at": captured_at or now,
        "published_at": now,
        "latency_ms": 0.0,
    }
    result.update(extra)
    return result


# Frame-based speech gate. Thresholds checked by scripts/validate_audio_text.py gate.
SPEECH_FRAME_MS = 20          # analysis frame length
SPEECH_MARGIN_DB = 10.0       # a voiced frame is this far above the clip's own noise floor
SPEECH_ABS_FLOOR_DB = -55.0   # ... and above this absolute level (dBFS, ~0.0018 rms)
SPEECH_MIN_VOICED = 0.10      # speech when at least this share of frames is voiced
SPEECH_LOUD_DB = -20.0        # frames this loud (~0.1 rms) always count: too loud to be background


def _frame_energy_db(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    size = max(1, int(sample_rate * SPEECH_FRAME_MS / 1000))
    count = samples.size // size
    frames = samples[:count * size].reshape(count, size).astype(np.float64)
    return 10.0 * np.log10(np.mean(np.square(frames), axis=1) + 1e-20)


def audio_quality(waveform: np.ndarray, sample_rate: int = 16000) -> dict:
    """Is there speech in this clip, and how usable is it?

    A frame is voiced when its energy rises SPEECH_MARGIN_DB above an adaptive
    noise floor (the clip's 10th-percentile frame energy) and above an absolute
    floor, or when it is louder than SPEECH_LOUD_DB. Quiet steady sounds (hiss,
    mains hum) never rise above their own floor, and digital silence never
    passes the absolute floor. No waveform normalisation.
    """
    samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        return {"rms": 0.0, "peak": 0.0, "clipping_ratio": 0.0, "silence_ratio": 1.0,
                "voiced_ratio": 0.0, "quality": 0.0, "status": "silence"}
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(np.square(samples))))
    clipping = float(np.mean(np.abs(samples) >= 0.99))
    silence = float(np.mean(np.abs(samples) < 0.01))

    energy_db = _frame_energy_db(samples, sample_rate)
    voiced = np.zeros(0, dtype=bool)
    if energy_db.size:
        threshold = max(float(np.percentile(energy_db, 10)) + SPEECH_MARGIN_DB, SPEECH_ABS_FLOOR_DB)
        voiced = (energy_db > threshold) | (energy_db >= SPEECH_LOUD_DB)
    voiced_ratio = float(voiced.mean()) if voiced.size else 0.0

    if voiced_ratio < SPEECH_MIN_VOICED:
        status, quality = "silence", 0.0
    elif clipping > 0.02:
        status, quality = "clipping", 0.3
    else:
        status = "speech"
        # Loudness of the voiced frames: -60 dBFS -> 0.25 (floor), -30 dBFS or louder -> 1.0.
        level_db = float(10.0 * np.log10(np.mean(np.power(10.0, energy_db[voiced] / 10.0))))
        level = min(1.0, max(0.25, (level_db + 60.0) / 30.0))
        coverage = 0.6 + 0.4 * min(1.0, voiced_ratio / 0.3)
        quality = level * coverage
    return {"rms": rms, "peak": peak, "clipping_ratio": clipping, "silence_ratio": silence,
            "voiced_ratio": round(voiced_ratio, 3), "quality": round(float(quality), 3),
            "status": status}


def normalize_audio(waveform: np.ndarray) -> np.ndarray:
    samples = np.asarray(waveform).reshape(-1)
    if np.issubdtype(samples.dtype, np.integer):
        scale = float(max(abs(np.iinfo(samples.dtype).min), np.iinfo(samples.dtype).max))
        samples = samples.astype(np.float32) / scale
    else:
        samples = samples.astype(np.float32)
    return np.nan_to_num(np.clip(samples, -1.0, 1.0))


def downmix_audio(samples: np.ndarray, channels: int = 1, planar: bool = False) -> np.ndarray:
    """Normalise a raw capture buffer to mono float32 at its native rate.

    WebRTC (aiortc/PyAV) delivers stereo *packed* s16 frames whose
    ``to_ndarray()`` is shaped (1, N * channels) with interleaved samples;
    planar formats are shaped (channels, N). Both are handled here.
    """
    mono = normalize_audio(samples)
    channels = max(1, int(channels))
    if channels > 1:
        usable = mono.size - mono.size % channels
        shaped = mono[:usable].reshape((channels, -1) if planar else (-1, channels))
        mono = shaped.mean(axis=0 if planar else 1, dtype=np.float32)
    return mono


def to_mono_16k(samples: np.ndarray, sample_rate: int, channels: int = 1,
                planar: bool = False, target_rate: int = 16000) -> np.ndarray:
    """Downmix and resample a capture buffer to mono float32 at ``target_rate``."""
    mono = downmix_audio(samples, channels, planar)
    sample_rate = int(sample_rate)
    if sample_rate <= 0 or mono.size == 0 or sample_rate == target_rate:
        return mono
    from scipy.signal import resample_poly  # polyphase FIR: cheap and anti-aliased
    divisor = math.gcd(sample_rate, target_rate)
    resampled = resample_poly(mono, target_rate // divisor, sample_rate // divisor)
    return np.clip(resampled, -1.0, 1.0).astype(np.float32)
