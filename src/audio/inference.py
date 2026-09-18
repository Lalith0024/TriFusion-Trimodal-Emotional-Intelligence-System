"""
src/audio/inference.py
──────────────────────
Audio emotion inference from raw 16 kHz waveform.

Flow:
  1. Wav2Vec2Processor normalises the waveform and creates attention masks.
  2. Model returns logits → softmax → RAVDESS-ordered probability dict.
  3. Probabilities are returned using RAVDESS label names, which already
     align with the unified 8-class schema (no remapping needed here).
  4. FusionInference.fuse() handles final alignment.

Graceful degradation:
  If no checkpoint is found, loads the pretrained base model
  (random classification head) so the system still starts and
  the dashboard can display placeholder values.
"""

import os
import torch
import numpy as np
from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
from config.emotions import RAVDESS_LABELS, UNIFIED_EMOTIONS
from src.pipeline.model_status import ModelStatus
import logging
import time
from src.pipeline.result_contract import audio_quality, normalize_audio, unavailable_result

logger = logging.getLogger(__name__)


class AudioInference:
    """
    Stateful audio inference engine.
    Instantiate once; call .predict(waveform) per audio chunk.
    """

    def __init__(self, model_path: str = None):
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        # Use a model strictly compatible with Wav2Vec2ForSequenceClassification
        fallback_model = "superb/wav2vec2-base-superb-er"

        # Resolve relative model_path to absolute path relative to project root
        target_path = model_path
        if model_path and not os.path.isabs(model_path):
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            target_path = os.path.join(project_root, model_path)

        # Check if local model directory is complete (must have config + weights)
        is_valid_local = (
            target_path
            and os.path.exists(target_path)
            and os.path.isdir(target_path)
            and (
                os.path.exists(os.path.join(target_path, "preprocessor_config.json"))
                or os.path.exists(os.path.join(target_path, "processor_config.json"))
                or os.path.exists(os.path.join(target_path, "config.json"))
            )
            and (
                os.path.exists(os.path.join(target_path, "model.safetensors"))
                or os.path.exists(os.path.join(target_path, "pytorch_model.bin"))
            )
        )



        model_src = target_path if is_valid_local else fallback_model
        loaded_src = model_src
        logger.info("Loading audio model from: %s", model_src)

        try:
            self.processor = AutoFeatureExtractor.from_pretrained(model_src)
        except Exception as e:
            if model_src == fallback_model:
                raise RuntimeError(f"Audio fallback processor could not be loaded: {e}") from e
            logger.warning("Failed to load audio processor from %s; using %s", model_src, fallback_model)
            self.processor = AutoFeatureExtractor.from_pretrained(fallback_model)
            loaded_src = fallback_model

        try:
            self.model = Wav2Vec2ForSequenceClassification.from_pretrained(loaded_src).to(self.device)
        except Exception as e:
            if loaded_src == fallback_model:
                raise RuntimeError(f"Audio fallback model could not be loaded: {e}") from e
            logger.warning("Failed to load audio model from %s; using %s", loaded_src, fallback_model)
            self.model = Wav2Vec2ForSequenceClassification.from_pretrained(fallback_model).to(self.device)
            self.processor = AutoFeatureExtractor.from_pretrained(fallback_model)
            loaded_src = fallback_model

        self.model.eval()
        label_count = int(getattr(self.model.config, "num_labels", len(self.model.config.id2label)))
        is_fallback = loaded_src == fallback_model
        self.status = ModelStatus(
            modality="audio", requested_source=model_path or "", loaded_source=loaded_src,
            mode="fallback" if is_fallback else "trained", label_count=label_count,
            device=str(self.device), ready=True,
            warning=(
                "Fallback audio model exposes four emotion classes; unsupported emotions remain unavailable."
                if is_fallback else None
            ),
        )

    def predict(self, waveform: np.ndarray, sample_rate: int = 16000) -> dict:
        """
        Run emotion inference on a single waveform chunk.

        Args:
            waveform:    1-D float32 numpy array at 16 kHz.
            sample_rate: Sampling rate of the waveform (should always be 16000).

        Returns:
            {
              "probabilities": dict[emotion → float],  # RAVDESS 8-class labels
              "dominant":      str,
              "confidence":    float
            }
        """
        captured_at = time.time()
        started = time.perf_counter()
        waveform = normalize_audio(waveform)
        quality_info = audio_quality(waveform)
        if quality_info["status"] == "silence":
            return unavailable_result("silence", captured_at=captured_at, input_quality=quality_info)

        inputs = self.processor(
            waveform,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(**inputs).logits
        
        # Initialize base probabilities
        probabilities = {label: 0.0 for label in RAVDESS_LABELS}
        num_labels = len(self.model.config.id2label)

        if num_labels == len(RAVDESS_LABELS):
            # Custom 8-class model (trained locally)
            probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
            for i, e in enumerate(RAVDESS_LABELS):
                probabilities[e] = float(probs[i] if probs.ndim > 0 else probs)
        else:
            # Community multi-class model (e.g. superb/wav2vec2-base-superb-er has 4 classes)
            probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
            
            for i in range(num_labels):
                label_name = self.model.config.id2label.get(i, self.model.config.id2label.get(str(i), ""))
                label = str(label_name).lower()
                
                # superb/wav2vec2-base-superb-er has: neu, hap, ang, sad
                if label == "neu": label = "neutral"
                elif label == "hap": label = "happy"
                elif label == "ang": label = "angry"
                elif label == "sad": label = "sad"
                
                if label in UNIFIED_EMOTIONS:
                    probabilities[label] += float(probs[i] if probs.ndim > 0 else probs)

        dominant = max(probabilities, key=probabilities.get)

        return {
            "probabilities": probabilities,
            "dominant":      dominant,
            "confidence":    probabilities[dominant],
            "status":        "valid" if quality_info["quality"] >= 0.25 else "low_quality",
            "available":     quality_info["quality"] >= 0.25,
            "quality":       quality_info["quality"],
            "model_reliability": 0.65 if self.status.mode == "fallback" else 1.0,
            "reason":        None if quality_info["quality"] >= 0.25 else quality_info["status"],
            "input_quality": quality_info,
            "captured_at": captured_at,
            "published_at": time.time(),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }
