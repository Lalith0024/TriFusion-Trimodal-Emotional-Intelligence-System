"""Shared contracts for modality results and lightweight input quality."""

from __future__ import annotations

import time
from typing import Optional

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


def audio_quality(waveform: np.ndarray) -> dict:
    samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        return {"rms": 0.0, "peak": 0.0, "clipping_ratio": 0.0, "silence_ratio": 1.0,
                "quality": 0.0, "status": "silence"}
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(np.square(samples))))
    clipping = float(np.mean(np.abs(samples) >= 0.99))
    silence = float(np.mean(np.abs(samples) < 0.01))
    if rms < 0.008:
        status, quality = "silence", 0.0
    elif clipping > 0.02:
        status, quality = "clipping", 0.3
    else:
        status = "speech"
        quality = min(1.0, max(0.2, rms / 0.08)) * max(0.2, 1.0 - clipping * 10)
    return {"rms": rms, "peak": peak, "clipping_ratio": clipping,
            "silence_ratio": silence, "quality": round(float(quality), 3), "status": status}


def normalize_audio(waveform: np.ndarray) -> np.ndarray:
    samples = np.asarray(waveform).reshape(-1)
    if np.issubdtype(samples.dtype, np.integer):
        scale = float(max(abs(np.iinfo(samples.dtype).min), np.iinfo(samples.dtype).max))
        samples = samples.astype(np.float32) / scale
    else:
        samples = samples.astype(np.float32)
    return np.nan_to_num(np.clip(samples, -1.0, 1.0))
