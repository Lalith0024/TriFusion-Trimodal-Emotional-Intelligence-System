"""
src/text/inference.py
─────────────────────
Text emotion from a transcript.

Default model: the public checkpoint ``SamLowe/roberta-base-go_emotions``
(roberta-base with a 28-label multi-label sigmoid head trained by its author on
GoEmotions). It is used as-is; this project did not fine-tune it. A local copy
(TEXT_MODEL_PATH, default models/text/roberta_goemotions) is preferred when
present so no download is needed.

Mapping to the unified 8 classes (multi-label head): take the MAX sigmoid score
inside each unified group (config/emotions.py GOEMOTIONS_TO_UNIFIED), then
normalise across the 8 groups. Summing instead lets the 10-label happy group
win flat sentences by counting. Calm only receives "relief", so it is rarely
dominant. An 8-output softmax checkpoint (this repo's training script) maps
by index.
"""

import logging
import time
from typing import Optional

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config.emotions import GOEMOTIONS_TO_UNIFIED, UNIFIED_EMOTIONS
from src.pipeline.model_status import (ModelStatus, configured_reliability, describe_checkpoint,
                                       hub_revision, resolve_device, resolve_local_dir)
from src.pipeline.result_contract import unavailable_result

logger = logging.getLogger(__name__)

DEFAULT_TEXT_MODEL = "SamLowe/roberta-base-go_emotions"
# Unmeasured defaults (project checkpoint / public checkpoint);
# models.text.reliability in config/config.yaml replaces them when set.
_RELIABILITY_TRAINED, _RELIABILITY_PUBLIC = 1.0, 0.75


def group_scores(label_scores: dict) -> dict:
    """GoEmotions sigmoid scores -> unified distribution (max per group, then normalised)."""
    grouped = {e: 0.0 for e in UNIFIED_EMOTIONS}
    for label, score in label_scores.items():
        unified = GOEMOTIONS_TO_UNIFIED.get(label)
        if unified:
            grouped[unified] = max(grouped[unified], float(score))
    total = sum(grouped.values())
    if total <= 0:
        return {e: (1.0 if e == "neutral" else 0.0) for e in UNIFIED_EMOTIONS}
    return {e: value / total for e, value in grouped.items()}


class TextInference:
    """
    Stateful text emotion inference engine.
    Instantiate once; call .predict(text) per transcription.
    """

    def __init__(self, model_path: Optional[str] = None):
        self.device = resolve_device()
        local_dir = resolve_local_dir(model_path)
        source = local_dir or DEFAULT_TEXT_MODEL
        logger.info("Loading text model from: %s", source)
        try:
            pin = {} if local_dir else {"revision": hub_revision(source)}
            self.tokenizer = AutoTokenizer.from_pretrained(source, **pin)
            self.model = AutoModelForSequenceClassification.from_pretrained(source, **pin).to(self.device)
        except Exception as e:
            if source == DEFAULT_TEXT_MODEL:
                raise RuntimeError(f"Text model {DEFAULT_TEXT_MODEL} could not be loaded: {e}") from e
            logger.warning("Failed to load text model from %s; using %s", source, DEFAULT_TEXT_MODEL)
            local_dir, source = None, DEFAULT_TEXT_MODEL
            pin = {"revision": hub_revision(source)}
            self.tokenizer = AutoTokenizer.from_pretrained(source, **pin)
            self.model = AutoModelForSequenceClassification.from_pretrained(source, **pin).to(self.device)
        self.model.eval()

        config = self.model.config
        self.labels = [str(config.id2label.get(i, config.id2label.get(str(i), ""))).strip().lower()
                       for i in range(config.num_labels)]
        self.index_mapped = config.num_labels == len(UNIFIED_EMOTIONS) and not any(
            label in GOEMOTIONS_TO_UNIFIED for label in self.labels)
        self.supported = list(UNIFIED_EMOTIONS)
        mode, loaded_source = describe_checkpoint(config.to_dict(), source, local_dir is not None)
        self.reliability = configured_reliability(
            "text", _RELIABILITY_TRAINED if mode == "trained" else _RELIABILITY_PUBLIC)

        warnings = []
        if mode == "pretrained":
            warnings.append("Pretrained third-party checkpoint used as-is; 28 multi-label "
                            "GoEmotions scores are grouped (max per class) and normalised.")
        if model_path and local_dir is None and model_path != DEFAULT_TEXT_MODEL:
            warnings.append(f"Requested text model {model_path!r} not found; loaded {DEFAULT_TEXT_MODEL}.")
        self.status = ModelStatus(
            modality="text", requested_source=model_path or DEFAULT_TEXT_MODEL, loaded_source=loaded_source,
            mode=mode, label_count=int(config.num_labels),
            device=str(self.device), ready=True, warning=" ".join(warnings) or None,
        )

    def predict(self, text: str) -> dict:
        """
        Classify the emotion expressed in `text`.

        Returns the shared result contract: "probabilities" (8 unified keys),
        "dominant", "confidence", "supported" (all 8), "text" (echoed back),
        quality fields and timings.
        """
        captured_at = time.time()
        started = time.perf_counter()
        if not text or len(text.strip()) < 2:
            return unavailable_result("empty_transcript", captured_at=captured_at, text=text or "",
                                      supported=list(self.supported))

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=128,
            truncation=True,
            padding=True
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(**inputs).logits.reshape(-1)

        if self.index_mapped:
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probabilities = {e: float(p) for e, p in zip(UNIFIED_EMOTIONS, probs)}
        else:
            scores = torch.sigmoid(logits).cpu().numpy()
            probabilities = group_scores(dict(zip(self.labels, np.asarray(scores, dtype=float))))

        dominant = max(probabilities, key=probabilities.get)

        return {
            "probabilities": probabilities,
            "dominant":      dominant,
            "confidence":    probabilities[dominant],
            "supported":     list(self.supported),
            "text":          text,
            "status":        "valid",
            "available":     True,
            "quality":       min(1.0, max(0.35, len(text.strip()) / 40.0)),
            "model_reliability": self.reliability,
            "reason":        None,
            "captured_at": captured_at,
            "published_at": time.time(),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }
