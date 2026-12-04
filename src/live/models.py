"""
src/live/models.py
──────────────────
Server-side models for the live API: Wav2Vec2 (voice emotion), Whisper tiny
(speech-to-text) and RoBERTa (text emotion). Face emotion runs in the browser.

  • Loaded once per process, in a background thread, so /health can answer
    "loading" straight away. CPU by default (see resolve_device), with
    torch.set_num_threads(TORCH_THREADS).
  • Each modality loads on its own: if one fails, its results come back as
    available:false / "model_unavailable" and everything else keeps working.
  • SIMULATION_MODE=true loads nothing and returns synthetic results.
  • At most AUDIO_WORKERS inferences run at once across all sessions.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
import zlib
from typing import Dict, Optional, Tuple

import numpy as np

from config.emotions import UNIFIED_EMOTIONS
from src.live.config import MAX_TRANSCRIPT_CHARS, LiveSettings, simulation_mode
from src.pipeline.result_contract import unavailable_result

logger = logging.getLogger(__name__)

LOADING, READY, UNAVAILABLE, SIMULATION = "loading", "ready", "unavailable", "simulation"

_SIM_TRANSCRIPTS = {
    "neutral":   "I'm just describing how my day went.",
    "happy":     "Honestly, today went better than I expected.",
    "sad":       "It's been a heavy week and I'm tired.",
    "angry":     "I'm fed up with how that was handled.",
    "fearful":   "I'm worried about what happens next.",
    "surprised": "Wow, I really did not see that coming.",
    "disgusted": "That whole thing just felt wrong to me.",
    "calm":      "I feel settled and at ease right now.",
}


def synthetic_results(waveform: np.ndarray) -> Tuple[dict, dict]:
    """Stand-ins for the model outputs in simulation mode (same clip → same result)."""
    rng = random.Random(zlib.crc32(np.ascontiguousarray(waveform)))
    voice = rng.choice(UNIFIED_EMOTIONS)
    # Words usually agree with the voice; sometimes they don't, so a demo shows incongruence too.
    words = voice if rng.random() < 0.7 else rng.choice(UNIFIED_EMOTIONS)
    now = time.time()

    def result(dominant: str, **extra) -> dict:
        weights = {emotion: rng.uniform(0.02, 0.10) for emotion in UNIFIED_EMOTIONS}
        weights[dominant] = rng.uniform(1.2, 2.4)
        total = sum(weights.values())
        probabilities = {emotion: weight / total for emotion, weight in weights.items()}
        return {"probabilities": probabilities, "dominant": dominant,
                "confidence": probabilities[dominant], "status": "valid", "available": True,
                "quality": 1.0, "model_reliability": 1.0, "reason": None,
                "captured_at": now, "published_at": now, "latency_ms": 0.0, **extra}

    return result(voice), result(words, text=_SIM_TRANSCRIPTS[words])


def _short_error(exc: BaseException) -> str:
    """Error type and a trimmed message for the health endpoint, with file paths removed."""
    import re
    message = re.sub(r"(/[^\s'\"]+)+", "<path>", str(exc)).strip()
    return f"{type(exc).__name__}: {message}"[:160]


def _download_missing_checkpoints() -> None:
    """A fresh host (Streamlit Cloud) has no weights yet: fetch the pinned ones once. No-op otherwise."""
    try:
        import importlib.util
        from pathlib import Path
        script = Path(__file__).resolve().parents[2] / "scripts" / "download_models.py"
        spec = importlib.util.spec_from_file_location("trifusion_download_models", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.main()
    except Exception:
        logger.warning("Model download failed; missing models will report unavailable", exc_info=True)


class ModelService:
    """Lazy, thread-safe, load-once bundle of the server-side models."""

    def __init__(self, settings: LiveSettings):
        self._settings = settings
        self._lock = threading.Lock()              # guards _started / _status
        self._started = False
        self._loaded = threading.Event()           # set once loading finished (ok or not)
        self._simulation: Optional[bool] = None    # frozen by the first warm()
        self._status = {"audio": LOADING, "text": LOADING}
        self._errors: Dict[str, str] = {}          # why a model failed to load (health shows it)
        self._slots = threading.BoundedSemaphore(settings.audio_workers)
        # Whisper's decoder and the fast tokenizer keep per-call state, so a
        # model is never run from two threads at once (matters when AUDIO_WORKERS > 1).
        self._audio_lock = threading.Lock()
        self._text_lock = threading.Lock()
        self._audio = None
        self._transcriber = None
        self._text = None

    # ------------------------------------------------------------- status --

    @property
    def simulation(self) -> bool:
        return simulation_mode() if self._simulation is None else self._simulation

    def statuses(self) -> Dict[str, str]:
        """{"audio": ..., "text": ...} — loading | ready | unavailable | simulation."""
        if self.simulation:
            return {"audio": SIMULATION, "text": SIMULATION}
        with self._lock:
            return dict(self._status)

    def load_errors(self) -> Dict[str, str]:
        """{"audio": "OSError: ..."} for models that failed to load; empty when all is well."""
        with self._lock:
            return dict(self._errors)

    def wait_until_loaded(self, timeout: Optional[float] = None) -> bool:
        return self._loaded.wait(timeout)

    # ------------------------------------------------------------ loading --

    def warm(self, block: bool = False) -> None:
        """Start loading in the background (idempotent). Returns at once unless ``block``."""
        with self._lock:
            if not self._started:
                self._started = True
                self._simulation = simulation_mode()
                if self._simulation:
                    self._loaded.set()
                else:
                    threading.Thread(target=self._load, name="live-model-loader", daemon=True).start()
        if block:
            self._loaded.wait()

    def _load(self) -> None:
        started = time.perf_counter()
        try:
            import torch
            torch.set_num_threads(self._settings.torch_threads)
        except Exception:
            logger.warning("Could not set torch thread count", exc_info=True)
        _download_missing_checkpoints()
        self._load_one("audio", self._load_audio)
        self._load_one("text", self._load_text)
        self._loaded.set()
        logger.info("Live models loaded in %.1fs: %s", time.perf_counter() - started, self.statuses())

    def _load_one(self, name: str, loader) -> None:
        try:
            loader()
            status = READY
        except Exception as exc:
            # Load errors carry paths / library messages, never user data.
            logger.error("Live %s model failed to load; that modality is unavailable", name, exc_info=True)
            status = UNAVAILABLE
            with self._lock:
                self._errors[name] = _short_error(exc)
        with self._lock:
            self._status[name] = status

    def _load_audio(self) -> None:
        from src.audio.inference import AudioInference
        self._audio = AudioInference(os.getenv("AUDIO_MODEL_PATH", "models/audio/wav2vec2_ravdess"))

    def _load_text(self) -> None:
        from src.text.inference import TextInference
        from src.text.transcriber import Transcriber
        # The shared Transcriber logs every transcript at DEBUG. Speech must never
        # reach the logs, so pin that logger at INFO whatever the root level is.
        transcriber_log = logging.getLogger("src.text.transcriber")
        if transcriber_log.level < logging.INFO:
            transcriber_log.setLevel(logging.INFO)
        self._transcriber = Transcriber(model_size="tiny")
        self._text = TextInference(os.getenv("TEXT_MODEL_PATH", "models/text/roberta_goemotions"))

    # ---------------------------------------------------------- inference --

    def analyze(self, waveform: np.ndarray) -> Tuple[dict, dict, Dict[str, float]]:
        """
        Blocking: voice emotion, then transcript → text emotion, for one clip of
        16 kHz float32 audio. Call it from a worker thread, never the event loop.

        Returns (audio_result, text_result, timings_ms). While the models are
        still loading both results are unavailable with reason "model_loading".
        """
        if self.simulation:
            audio, text = synthetic_results(waveform)
            return audio, text, {}
        if not self._loaded.is_set():
            self.warm()
            return unavailable_result("model_loading"), unavailable_result("model_loading", text=""), {}

        queued = time.perf_counter()
        with self._slots:
            started = time.perf_counter()
            audio = self._predict_audio(waveform)
            between = time.perf_counter()
            text = self._predict_text(waveform)
            done = time.perf_counter()
        return audio, text, {
            "wait_ms": round((started - queued) * 1000, 1),
            "audio_ms": round((between - started) * 1000, 1),
            "text_ms": round((done - between) * 1000, 1),
        }

    def _predict_audio(self, waveform: np.ndarray) -> dict:
        if self._audio is None:
            return unavailable_result("model_unavailable")
        try:
            with self._audio_lock:
                return self._audio.predict(waveform)
        except Exception as exc:
            # Type only: one modality failing must not fail the request or leak input.
            logger.warning("Live audio inference failed (%s)", type(exc).__name__)
            return unavailable_result("inference_error")

    def _predict_text(self, waveform: np.ndarray) -> dict:
        """
        Transcript → text emotion. The transcript is kept even when the emotion
        model is missing or fails: the agent still needs the words.
        """
        if self._transcriber is None:
            return unavailable_result("model_unavailable", text="")
        transcript = ""
        try:
            with self._text_lock:
                transcript = (self._transcriber.transcribe(waveform) or "").strip()[:MAX_TRANSCRIPT_CHARS]
                if not transcript:
                    return unavailable_result("empty_transcript", text="")
                if self._text is None:
                    return unavailable_result("model_unavailable", text=transcript)
                return self._text.predict(transcript)
        except Exception as exc:
            logger.warning("Live text inference failed (%s)", type(exc).__name__)
            return unavailable_result("inference_error", text=transcript)
