"""
src/audio/inference.py
──────────────────────
Speech emotion from a raw 16 kHz waveform.

Default model: the public checkpoint ``superb/wav2vec2-base-superb-er``
(wav2vec2-base with a 4-class head trained by its authors on IEMOCAP: neutral,
happy, angry, sad). It is used as-is; this project did not fine-tune it. A
local copy (AUDIO_MODEL_PATH, default models/audio/wav2vec2_ravdess) is
preferred when present so no download is needed.

Flow:
  1. A frame-based speech gate (result_contract.audio_quality) rejects silence,
     hiss and hum before the model runs.
  2. Feature extractor -> logits -> softmax over the model's own labels.
  3. Each label is mapped to the unified 8-class space; classes the model
     cannot output stay at 0.0 and are absent from ``supported``.
"""

import logging
import time
from typing import Optional

import numpy as np
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification

from config.emotions import AUDIO_LABEL_ALIASES, RAVDESS_LABELS, UNIFIED_EMOTIONS
from src.pipeline.model_status import (ModelStatus, configured_reliability, describe_checkpoint,
                                       hub_revision, resolve_device, resolve_local_dir)
from src.pipeline.result_contract import audio_quality, normalize_audio, unavailable_result

logger = logging.getLogger(__name__)

DEFAULT_AUDIO_MODEL = "superb/wav2vec2-base-superb-er"
# Unmeasured defaults (project checkpoint / public checkpoint);
# models.audio.reliability in config/config.yaml replaces them when set.
_RELIABILITY_TRAINED, _RELIABILITY_PUBLIC = 1.0, 0.65


def _label_map(config, fallback_order) -> dict:
    """Model output index -> unified label, from the checkpoint's own id2label.

    Generic names (LABEL_0 ...) on a head with as many outputs as
    ``fallback_order`` use that order (how this repo's training scripts save).
    """
    id2label = {int(k): str(v).strip().lower() for k, v in (config.id2label or {}).items()}
    mapping = {i: AUDIO_LABEL_ALIASES[name] for i, name in id2label.items() if name in AUDIO_LABEL_ALIASES}
    if not mapping and len(id2label) == len(fallback_order):
        mapping = dict(enumerate(fallback_order))
    return mapping


class AudioInference:
    """
    Stateful audio inference engine.
    Instantiate once; call .predict(waveform) per audio chunk.
    """

    def __init__(self, model_path: Optional[str] = None):
        self.device = resolve_device()
        local_dir = resolve_local_dir(model_path)
        source = local_dir or DEFAULT_AUDIO_MODEL
        logger.info("Loading audio model from: %s", source)
        try:
            pin = {} if local_dir else {"revision": hub_revision(source)}
            self.processor = AutoFeatureExtractor.from_pretrained(source, **pin)
            self.model = Wav2Vec2ForSequenceClassification.from_pretrained(source, **pin).to(self.device)
        except Exception as e:
            if source == DEFAULT_AUDIO_MODEL:
                raise RuntimeError(f"Audio model {DEFAULT_AUDIO_MODEL} could not be loaded: {e}") from e
            logger.warning("Failed to load audio model from %s; using %s", source, DEFAULT_AUDIO_MODEL)
            local_dir, source = None, DEFAULT_AUDIO_MODEL
            pin = {"revision": hub_revision(source)}
            self.processor = AutoFeatureExtractor.from_pretrained(source, **pin)
            self.model = Wav2Vec2ForSequenceClassification.from_pretrained(source, **pin).to(self.device)
        self.model.eval()

        self.label_map = _label_map(self.model.config, RAVDESS_LABELS)
        mapped = set(self.label_map.values())
        self.supported = [e for e in UNIFIED_EMOTIONS if e in mapped]
        mode, loaded_source = describe_checkpoint(self.model.config.to_dict(), source, local_dir is not None)
        self.reliability = configured_reliability(
            "audio", _RELIABILITY_TRAINED if mode == "trained" else _RELIABILITY_PUBLIC)

        warnings = []
        if mode == "pretrained":
            warnings.append(f"Pretrained third-party checkpoint used as-is; outputs {len(self.supported)} "
                            f"of {len(UNIFIED_EMOTIONS)} emotions ({', '.join(self.supported)}).")
        if model_path and local_dir is None and model_path != DEFAULT_AUDIO_MODEL:
            warnings.append(f"Requested audio model {model_path!r} not found; loaded {DEFAULT_AUDIO_MODEL}.")
        self.status = ModelStatus(
            modality="audio", requested_source=model_path or DEFAULT_AUDIO_MODEL, loaded_source=loaded_source,
            mode=mode, label_count=int(self.model.config.num_labels),
            device=str(self.device), ready=True, warning=" ".join(warnings) or None,
        )

    def predict(self, waveform: np.ndarray, sample_rate: int = 16000) -> dict:
        """
        Run emotion inference on a single waveform chunk.

        Args:
            waveform:    1-D float32 numpy array at 16 kHz.
            sample_rate: Sampling rate of the waveform (must be 16000).

        Returns the shared result contract: "probabilities" (all 8 unified
        keys; unsupported ones are 0.0), "dominant", "confidence", "supported"
        (the unified classes this model can output), quality fields and timings.
        """
        captured_at = time.time()
        started = time.perf_counter()
        waveform = normalize_audio(waveform)
        quality_info = audio_quality(waveform, sample_rate)
        if quality_info["status"] == "silence":
            return unavailable_result("silence", captured_at=captured_at, input_quality=quality_info,
                                      supported=list(self.supported))

        inputs = self.processor(
            waveform,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).reshape(-1).cpu().numpy()

        probabilities = {e: 0.0 for e in UNIFIED_EMOTIONS}
        for index, unified in self.label_map.items():
            probabilities[unified] += float(probs[index])
        dominant = max(probabilities, key=probabilities.get)
        usable = quality_info["quality"] >= 0.25

        return {
            "probabilities": probabilities,
            "dominant":      dominant,
            "confidence":    probabilities[dominant],
            "supported":     list(self.supported),
            "status":        "valid" if usable else "low_quality",
            "available":     usable,
            "quality":       quality_info["quality"],
            "model_reliability": self.reliability,
            "reason":        None if usable else quality_info["status"],
            "input_quality": quality_info,
            "captured_at": captured_at,
            "published_at": time.time(),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }
