"""
src/fusion/inference.py
───────────────────────
Full trimodal fusion inference pipeline.

This is the central coordinator — it:
  1. Extracts probability vectors from each modality result dict.
  2. Computes incongruence score BEFORE fusion (uses raw modality signals).
  3. Runs FusionMLP to produce the final weighted probability distribution.
  4. Returns a comprehensive result dict that feeds into AgentState.

Graceful degradation:
  If no fusion checkpoint exists, FusionMLP uses its random-init weights.
  The output will still be a valid probability distribution — just not
  particularly meaningful until the model is trained.
"""

import math
import time

from src.fusion.incongruence import compute_incongruence, get_incongruence_label
from config.emotions import UNIFIED_EMOTIONS
from src.pipeline.model_status import ModelStatus
import logging

logger = logging.getLogger(__name__)

class FusionInference:
    """
    Trimodal fusion inference engine.
    Instantiate once; call .fuse(vision_result, audio_result, text_result) per frame.
    """

    def __init__(self, fusion_model_path: str = None):
        # The legacy MLP was trained on synthetic, always-present inputs. It is
        # retained as an artifact, but not used for live decisions until it has
        # a synchronized evaluation report and a missing-modality contract.
        self.status = ModelStatus(
            modality="fusion", requested_source=fusion_model_path,
            loaded_source="reliability-weighted-v1", mode="deterministic",
            label_count=len(UNIFIED_EMOTIONS), device="cpu", ready=True,
            warning="Legacy synthetic-data MLP is not used for live decisions.",
        )

    @staticmethod
    def _reliability(result: dict, now: float) -> float:
        if not result.get("available", True):
            return 0.0
        quality = float(result.get("quality", 1.0))
        model_reliability = float(result.get("model_reliability", 1.0))
        captured_at = float(result.get("captured_at", now))
        age = max(0.0, now - captured_at)
        freshness = math.exp(-age / 5.0)
        return max(0.0, min(1.0, quality * model_reliability * freshness))

    def fuse(
        self,
        vision_result: dict,
        audio_result:  dict,
        text_result:   dict
    ) -> dict:
        """
        Combine three modality outputs into the final fused emotion state.

        Args:
            vision_result: Output dict from VisionInference.predict().
            audio_result:  Output dict from AudioInference.predict().
            text_result:   Output dict from TextInference.predict().

        Returns:
            Comprehensive fusion result dict including incongruence score,
            fused probabilities, dominant emotion, and per-modality results.
        """
        now = time.time()
        results = {"vision": vision_result, "audio": audio_result, "text": text_result}
        weights = {name: self._reliability(result, now) for name, result in results.items()}
        active = [name for name, weight in weights.items() if weight >= 0.1]

        if not active:
            return {
                "fused_probabilities": {e: 0.0 for e in UNIFIED_EMOTIONS},
                "dominant_emotion": "unknown", "confidence": 0.0,
                "status": "unavailable", "available": False,
                "reason": "no_reliable_modalities", "active_modalities": [],
                "modality_weights": weights, "disagreement_score": None,
                "incongruence_score": None, "incongruence_label": "INSUFFICIENT DATA",
                "incongruence_color": "#64748b", "modality_results": results,
            }

        weight_total = sum(weights[name] for name in active)
        fused_dict = {
            emotion: sum(
                weights[name] * float(results[name].get("probabilities", {}).get(emotion, 0.0))
                for name in active
            ) / weight_total
            for emotion in UNIFIED_EMOTIONS
        }
        probability_total = sum(fused_dict.values())
        if probability_total > 0:
            fused_dict = {emotion: value / probability_total for emotion, value in fused_dict.items()}
        dominant = max(fused_dict, key=fused_dict.get)

        if len(active) >= 2:
            active_probs = [results[name]["probabilities"] for name in active]
            incongruence_score = compute_incongruence(*active_probs)
            incongruence_label, incongruence_color = get_incongruence_label(incongruence_score)
        else:
            incongruence_score = None
            incongruence_label, incongruence_color = "INSUFFICIENT DATA", "#64748b"

        return {
            "fused_probabilities": fused_dict,
            "dominant_emotion":    dominant,
            "confidence":          fused_dict[dominant],
            "status":              "valid" if len(active) >= 2 else "partial",
            "available":           True,
            "reason":              None if len(active) >= 2 else "single_modality_only",
            "active_modalities":   active,
            "modality_weights":    weights,
            "disagreement_score":  incongruence_score,
            "incongruence_score":  incongruence_score,
            "incongruence_label":  incongruence_label,
            "incongruence_color":  incongruence_color,
            "modality_results": results,
            "published_at": now,
        }
