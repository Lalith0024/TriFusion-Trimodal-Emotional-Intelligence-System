"""
src/fusion/inference.py
───────────────────────
Trimodal fusion: face, voice and words -> one emotion state + incongruence.

  1. Each modality gets a weight w = quality x model_reliability x freshness
     (freshness = exp(-age / 5 s)); a modality is active when w >= 0.1 and it
     carries probability mass.
  2. Support-aware reliability-weighted averaging. A model that cannot output
     a class (vision has no "calm"; the 4-class audio model has no fearful,
     surprised, disgusted or calm) must not vote 0 for it:
        fused[c] = sum_m w_m p_m[c] [c in S_m] / sum_m w_m [c in S_m]
     then renormalised; a class no active modality supports gets 0.
     S_m is the result's "supported" list (default: vision -> the 7 FER2013
     classes, audio and text -> all 8) plus any class the result gives mass
     to (a model that emits a class can express it).
  3. Incongruence across active modalities (src/fusion/incongruence.py).

The legacy FusionMLP (fusion_model.py) was trained on synthetic data and is
not used for live decisions.
"""

import math
import time

from config.emotions import FER2013_LABELS, UNIFIED_EMOTIONS
from src.fusion.incongruence import (
    CONFIG, DEFAULT_METHOD, get_incongruence_label, pairwise_incongruence,
    support_mask, to_vector, valence,
)
from src.pipeline.model_status import ModelStatus

MODALITIES = ("vision", "audio", "text")
DEFAULT_SUPPORT = {"vision": tuple(FER2013_LABELS), "audio": tuple(UNIFIED_EMOTIONS),
                   "text": tuple(UNIFIED_EMOTIONS)}
MIN_ACTIVE_WEIGHT = 0.1


def _reliability_priors() -> dict:
    """models.<modality>.reliability from config.yaml, when present and in [0, 1]."""
    priors = {}
    for name in MODALITIES:
        value = ((CONFIG.get("models") or {}).get(name) or {}).get("reliability")
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and 0.0 <= value <= 1.0:
            priors[name] = value
    return priors


RELIABILITY_PRIORS = _reliability_priors()


def _finite(value, default: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


class FusionInference:
    """
    Trimodal fusion inference engine.
    Instantiate once; call .fuse(vision_result, audio_result, text_result) per frame.
    """

    def __init__(self, fusion_model_path: str = None, method: str = None):
        self.method = method or DEFAULT_METHOD
        self.status = ModelStatus(
            modality="fusion", requested_source=fusion_model_path,
            loaded_source="reliability-weighted-v2-support-aware", mode="deterministic",
            label_count=len(UNIFIED_EMOTIONS), device="cpu", ready=True,
            warning="Legacy synthetic-data MLP is not used for live decisions.",
        )

    @staticmethod
    def _reliability(result: dict, now: float, prior: float = 1.0) -> float:
        if not result.get("available", True):
            return 0.0
        quality = _finite(result.get("quality", 1.0), 0.0)
        model_reliability = _finite(result.get("model_reliability", prior), 0.0)
        captured_at = _finite(result.get("captured_at", now), now)
        age = max(0.0, now - captured_at)
        freshness = math.exp(-age / 5.0)
        return max(0.0, min(1.0, quality * model_reliability * freshness))

    @staticmethod
    def _support(name: str, result: dict, probabilities) -> tuple:
        """Declared support (or the modality default) plus every class carrying mass."""
        declared = result.get("supported")
        if not isinstance(declared, (list, tuple, set, frozenset)):
            declared = DEFAULT_SUPPORT.get(name, UNIFIED_EMOTIONS)
        mask = support_mask(declared) | (probabilities > 0)
        return tuple(e for e, keep in zip(UNIFIED_EMOTIONS, mask) if keep)

    def fuse(
        self,
        vision_result: dict,
        audio_result:  dict,
        text_result:   dict
    ) -> dict:
        """
        Combine three modality outputs into the final fused emotion state.

        Returns a dict with fused probabilities, dominant emotion, weights,
        incongruence score / label / colour / method / detail, and per-modality
        valence (see module docstring).
        """
        now = time.time()
        results = {"vision": vision_result, "audio": audio_result, "text": text_result}
        weights = {name: self._reliability(result, now, RELIABILITY_PRIORS.get(name, 1.0))
                   for name, result in results.items()}
        vectors = {name: to_vector(result.get("probabilities") or {}) for name, result in results.items()}
        active = [name for name in MODALITIES
                  if weights[name] >= MIN_ACTIVE_WEIGHT and vectors[name].sum() > 0]

        if not active:
            return {
                "fused_probabilities": {e: 0.0 for e in UNIFIED_EMOTIONS},
                "dominant_emotion": "unknown", "confidence": 0.0,
                "status": "unavailable", "available": False,
                "reason": "no_reliable_modalities", "active_modalities": [],
                "modality_weights": weights, "disagreement_score": None,
                "incongruence_score": None, "incongruence_label": "INSUFFICIENT DATA",
                "incongruence_color": "#64748b", "incongruence_method": self.method,
                "valence": {}, "modality_results": results,
            }

        supports = {name: self._support(name, results[name], vectors[name]) for name in active}
        numerator = sum(weights[n] * vectors[n] * support_mask(supports[n]) for n in active)
        denominator = sum(weights[n] * support_mask(supports[n]) for n in active)
        fused = [num / den if den > 0 else 0.0 for num, den in zip(numerator, denominator)]
        total = sum(fused)
        fused_dict = {e: (float(v) / total if total > 0 else 0.0) for e, v in zip(UNIFIED_EMOTIONS, fused)}
        dominant = max(fused_dict, key=fused_dict.get)
        valences = {name: valence(results[name]["probabilities"]) for name in active}

        method = self.method
        detail = None
        if len(active) >= 2:
            pair_scores, method = pairwise_incongruence(
                *(results[name]["probabilities"] for name in active),
                supports=[supports[name] for name in active], method=self.method,
            )
            incongruence_score = (float(sum(pair_scores.values()) / len(pair_scores))
                                  if pair_scores else 0.0)
            incongruence_label, incongruence_color = get_incongruence_label(incongruence_score)
            if pair_scores:
                (i, j), max_score = max(pair_scores.items(), key=lambda item: item[1])
                detail = {"max_pair": [active[i], active[j]], "max_pair_score": max_score,
                          "direction": self._direction(active[i], active[j], valences)}
        else:
            incongruence_score = None
            incongruence_label, incongruence_color = "INSUFFICIENT DATA", "#64748b"

        output = {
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
            "incongruence_method": method,
            "valence":             valences,
            "modality_results": results,
            "published_at": now,
        }
        if detail is not None:
            output["incongruence_detail"] = detail
        return output

    @staticmethod
    def _direction(a: str, b: str, valences: dict) -> str:
        gap = valences[a] - valences[b]
        if abs(gap) < 0.1:
            return f"{a} and {b} have similar valence"
        high, low = (a, b) if gap > 0 else (b, a)
        return f"{high} more positive than {low}"
