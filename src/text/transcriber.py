"""
src/text/transcriber.py
───────────────────────
Whisper speech-to-text, guarded against text invented from silence or noise.

Design choices:
  • "tiny" model (~39 M params) on CPU, FP32 (fp16 is unsupported on CPU).
  • language="en" skips language detection.
  • The frame-based speech gate (result_contract.audio_quality) runs first:
    silence, hiss and hum never reach Whisper, which also saves its CPU time.
  • temperature=0 only: Whisper's default retries at higher temperatures are
    the usual source of invented text on noise.
  • condition_on_previous_text=False: no hallucination carry-over.
  • Segments are dropped when Whisper itself doubts them (no_speech_prob,
    avg_logprob, compression ratio), and stock filler phrases ("Thank you.")
    are dropped when Whisper is unsure there was speech at all.
  • Transcripts are user speech: never logged, only their length.
Checked by scripts/validate_audio_text.py whisper.
"""

import logging
import re

import numpy as np
import whisper

from src.pipeline.result_contract import audio_quality, to_mono_16k

logger = logging.getLogger(__name__)

NO_SPEECH_MAX = 0.6          # drop a segment Whisper rates as probably non-speech
LOGPROB_MIN = -1.0           # Whisper's own default failure threshold
COMPRESSION_MAX = 2.4        # repetitive text ("you you you ...")
FILLER_NO_SPEECH_MAX = 0.4   # stricter bar for the phrases Whisper invents on silence
KNOWN_FILLERS = {"thank you", "thanks for watching", "thank you for watching",
                 "thank you so much for watching", "you", "please subscribe"}


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z ]+", "", text.lower()).strip()


def keep_segment(segment: dict) -> bool:
    """False for a segment that is likely invented rather than heard."""
    text = (segment.get("text") or "").strip()
    no_speech = float(segment.get("no_speech_prob", 0.0))
    if not text or no_speech > NO_SPEECH_MAX:
        return False
    if float(segment.get("avg_logprob", 0.0)) < LOGPROB_MIN:
        return False
    if float(segment.get("compression_ratio", 0.0)) > COMPRESSION_MAX:
        return False
    return not (_normalise(text) in KNOWN_FILLERS and no_speech > FILLER_NO_SPEECH_MAX)


class Transcriber:
    """
    Wraps OpenAI Whisper for low-latency speech-to-text.
    The output text is passed directly to TextInference.predict().
    """

    def __init__(self, model_size: str = "tiny"):
        """
        Args:
            model_size: One of "tiny", "base", "small", "medium", "large".
                        "tiny" is recommended for real-time use on CPU.
        """
        logger.info("Loading Whisper '%s' model...", model_size)
        self.model = whisper.load_model(model_size)
        logger.info("Whisper loaded successfully.")

    def transcribe(self, waveform: np.ndarray, sample_rate: int = 16000) -> str:
        """
        Transcribe an audio waveform to text.

        Args:
            waveform:    1-D mono waveform (float in [-1, 1] or integer PCM).
            sample_rate: Source sampling rate; resampled to 16 kHz when different
                         (Whisper does not resample arrays itself).

        Returns:
            Stripped transcription string. Empty string if no speech was heard.
        """
        audio = to_mono_16k(waveform, sample_rate)
        if audio.size == 0 or audio_quality(audio)["status"] == "silence":
            return ""
        result = self.model.transcribe(
            audio,
            language="en",
            fp16=False,
            temperature=0.0,
            condition_on_previous_text=False,
            no_speech_threshold=NO_SPEECH_MAX,
            logprob_threshold=LOGPROB_MIN,
            compression_ratio_threshold=COMPRESSION_MAX,
        )
        text = " ".join(s["text"].strip() for s in result.get("segments", []) if keep_segment(s)).strip()
        logger.debug("Transcribed %d characters", len(text))
        return text
