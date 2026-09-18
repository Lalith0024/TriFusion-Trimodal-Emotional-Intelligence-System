"""
src/text/inference.py
─────────────────────
Text emotion inference using fine-tuned RoBERTa.

Flow:
  1. Tokenise input text with RobertaTokenizerFast (max 128 tokens).
  2. Model returns logits → softmax → unified 8-class probability dict.
  3. Short/empty text (< 2 chars) bypasses the model and returns a
     uniform distribution to avoid over-confident neutral predictions.

The probability dict keys follow UNIFIED_EMOTIONS order so FusionInference
can concat them with vision and audio tensors without any re-indexing.
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from config.emotions import UNIFIED_EMOTIONS
from src.pipeline.model_status import ModelStatus
import logging
import time
from src.pipeline.result_contract import unavailable_result

logger = logging.getLogger(__name__)


class TextInference:
    """
    Stateful text emotion inference engine.
    Instantiate once; call .predict(text) per transcription.
    """

    def __init__(self, model_path: str = None):
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        fallback_model = "SamLowe/roberta-base-go_emotions"

        target_path = model_path
        if model_path and not os.path.isabs(model_path):
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            target_path = os.path.join(project_root, model_path)

        is_valid_local = (
            target_path
            and os.path.isdir(target_path)
            and os.path.exists(os.path.join(target_path, "config.json"))
            and (
                os.path.exists(os.path.join(target_path, "model.safetensors"))
                or os.path.exists(os.path.join(target_path, "pytorch_model.bin"))
            )
        )
        model_src = target_path if is_valid_local else fallback_model
        loaded_src = model_src

        logger.info(f"Loading text model from: {model_src}")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_src)
        except Exception as e:
            if model_src == fallback_model:
                raise RuntimeError(f"Text fallback tokenizer could not be loaded: {e}") from e
            logger.warning("Failed to load text tokenizer from %s; using %s", model_src, fallback_model)
            self.tokenizer = AutoTokenizer.from_pretrained(fallback_model)
            loaded_src = fallback_model

        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(loaded_src).to(self.device)
        except Exception as e:
            if loaded_src == fallback_model:
                raise RuntimeError(f"Text fallback model could not be loaded: {e}") from e
            logger.warning("Failed to load text model from %s; using %s", loaded_src, fallback_model)
            self.model = AutoModelForSequenceClassification.from_pretrained(fallback_model).to(self.device)
            self.tokenizer = AutoTokenizer.from_pretrained(fallback_model)
            loaded_src = fallback_model

        self.model.eval()
        label_count = int(getattr(self.model.config, "num_labels", len(self.model.config.id2label)))
        is_fallback = loaded_src == fallback_model
        self.status = ModelStatus(
            modality="text", requested_source=model_path or "", loaded_source=loaded_src,
            mode="fallback" if is_fallback else "trained", label_count=label_count,
            device=str(self.device), ready=True,
            warning=(
                "Fallback text model is multi-label; grouped scores are normalized for fusion."
                if is_fallback else None
            ),
        )


    def predict(self, text: str) -> dict:
        """
        Classify the emotion expressed in `text`.

        Args:
            text: Transcribed speech string (or any freeform text).

        Returns:
            {
              "probabilities": dict[emotion → float],
              "dominant":      str,
              "confidence":    float,
              "text":          str   (echoed back for logging/display)
            }
        """
        # Short text → uniform distribution to avoid noise-driven predictions
        captured_at = time.time()
        started = time.perf_counter()
        if not text or len(text.strip()) < 2:
            return unavailable_result("empty_transcript", captured_at=captured_at, text=text or "")

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=128,
            truncation=True,
            padding=True
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(**inputs).logits
            
        # Initialize base probabilities
        probabilities = {e: 0.0 for e in UNIFIED_EMOTIONS}
        num_labels = len(self.model.config.id2label)

        if num_labels == len(UNIFIED_EMOTIONS):
            # Custom 8-class model (trained locally, uses softmax)
            probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
            for i, e in enumerate(UNIFIED_EMOTIONS):
                probabilities[e] = float(probs[i] if probs.ndim > 0 else probs)
        else:
            # Community 28-class model (e.g. SamLowe) uses sigmoid for multi-label
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()
            
            import numpy as np
            if np.sum(probs) > 0:
                probs = probs / np.sum(probs) # Normalize to create a valid distribution
                
            from config.emotions import GOEMOTIONS_TO_UNIFIED
            for i in range(num_labels):
                label_name = self.model.config.id2label.get(i, self.model.config.id2label.get(str(i), ""))
                label = str(label_name).lower()
                unified = GOEMOTIONS_TO_UNIFIED.get(label, "neutral")
                probabilities[unified] += float(probs[i] if probs.ndim > 0 else probs)

        dominant = max(probabilities, key=probabilities.get)

        return {
            "probabilities": probabilities,
            "dominant":      dominant,
            "confidence":    probabilities[dominant],
            "text":          text,
            "status":        "valid",
            "available":     True,
            "quality":       min(1.0, max(0.35, len(text.strip()) / 40.0)),
            "model_reliability": 0.75 if self.status.mode == "fallback" else 1.0,
            "reason":        None,
            "captured_at": captured_at,
            "published_at": time.time(),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }
