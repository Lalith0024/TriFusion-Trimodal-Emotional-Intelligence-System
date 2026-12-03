"""
src/fusion/incongruence.py
──────────────────────────
Cross-modal incongruence: how strongly face, voice and words disagree.

When a person's facial expression, voice tone and words tell different
emotional stories it can indicate masking ("I'm fine" with a sad face),
social desirability bias or genuine ambiguity.

Measure
  Every method is a Jensen-Shannon divergence (a bounded, symmetrised KL):
    JSD(P, Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M),   M = (P + Q) / 2
  in nats, divided by ln 2, so each pair score lies in [0, 1] exactly
  (0 = identical, 1 = disjoint support). With three modalities the score is
  the mean of the pairwise scores.

Methods (choose with config fusion.incongruence_method or method=...)
  jsd_distress  each distribution collapsed to (negative, non-negative),
                negative = sad + angry + fearful + disgusted. Targets masking:
                one channel shows distress while another does not.
  jsd_valence3  collapsed to (negative, neutral + calm + surprised, happy).
  jsd_shared    the full distribution restricted to the classes both models
                of a pair can output, renormalised. A pair is skipped when either
                side keeps < 0.2 of its mass there; if every pair is skipped
                the score falls back to jsd_valence3.
  symkl_legacy  the original mean symmetric KL / 2.08, clamped. Kept only for
                comparison: symmetric KL is unbounded (ln 8 bounds entropy, not
                KL), so it saturates on unrelated peaky distributions and
                treats structural zeros (a class a model cannot output) as
                disagreement.

Collapsing to coarse groups makes jsd_distress and jsd_valence3 insensitive
to structural zeros, because every group contains classes that every
modality's model supports.
"""

import logging
import math
import os
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

from config.emotions import UNIFIED_EMOTIONS

logger = logging.getLogger(__name__)

METHODS = ("js_blend", "jsd_distress", "jsd_valence3", "jsd_shared", "symkl_legacy")
# js_blend weights: distress (negative vs not) and the full 8-emotion match.
_BLEND_DISTRESS, _BLEND_FULL = 0.7, 0.4   # sum > 1 on purpose; clamped to 1
NEGATIVE_EMOTIONS = ("sad", "angry", "fearful", "disgusted")
_GROUPS = {
    "jsd_distress": (NEGATIVE_EMOTIONS, ("neutral", "happy", "surprised", "calm")),
    "jsd_valence3": (NEGATIVE_EMOTIONS, ("neutral", "calm", "surprised"), ("happy",)),
}
_SHARED_MIN_MASS = 0.2
_MAX_KL_8CLASS = 2.08          # legacy normaliser (symkl_legacy only)
_LN2 = math.log(2.0)
_INDEX = {emotion: i for i, emotion in enumerate(UNIFIED_EMOTIONS)}


def _load_config() -> dict:
    path = os.path.join(os.path.dirname(__file__), "../../config/config.yaml")
    try:
        with open(path) as handle:
            return yaml.safe_load(handle) or {}
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Could not read config.yaml (%s); using fusion defaults.", type(exc).__name__)
        return {}


CONFIG = _load_config()
_THRESHOLDS = CONFIG.get("thresholds") or {}
INCONGRUENCE_MED = float(_THRESHOLDS.get("incongruence_med", 0.3))
INCONGRUENCE_HIGH = float(_THRESHOLDS.get("incongruence_high", 0.7))
_configured = (CONFIG.get("fusion") or {}).get("incongruence_method")
DEFAULT_METHOD = _configured if _configured in METHODS else "js_blend"
if _configured and _configured not in METHODS:
    logger.warning("Unknown fusion.incongruence_method %r; using %s.", _configured, DEFAULT_METHOD)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def to_vector(probabilities: Mapping[str, float]) -> np.ndarray:
    """
    Probability dict -> float64 array in UNIFIED_EMOTIONS order, renormalised.
    Missing, negative and non-finite entries count as 0; an all-zero input
    stays all-zero (callers treat it as "no evidence").
    """
    values = []
    for emotion in UNIFIED_EMOTIONS:
        try:
            value = float(probabilities.get(emotion, 0.0))
        except (TypeError, ValueError):
            value = 0.0
        values.append(value if math.isfinite(value) and value > 0.0 else 0.0)
    arr = np.asarray(values, dtype=np.float64)
    total = arr.sum()
    return arr / total if total > 0 else arr


def support_mask(supported: Optional[Iterable[str]]) -> np.ndarray:
    """Boolean mask over UNIFIED_EMOTIONS; None means every class is supported."""
    if supported is None:
        return np.ones(len(UNIFIED_EMOTIONS), dtype=bool)
    mask = np.zeros(len(UNIFIED_EMOTIONS), dtype=bool)
    for emotion in supported:
        if emotion in _INDEX:
            mask[_INDEX[emotion]] = True
    return mask


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (natural-log JSD / ln 2), in [0, 1]."""
    m = 0.5 * (p + q)

    def kl_to_m(x: np.ndarray) -> float:
        nz = x > 0                       # 0 * log 0 = 0; m > 0 wherever x > 0
        return float(np.sum(x[nz] * np.log(x[nz] / m[nz])))

    value = (0.5 * kl_to_m(p) + 0.5 * kl_to_m(q)) / _LN2
    return min(1.0, max(0.0, value))


def _collapse(p: np.ndarray, groups: Sequence[Sequence[str]]) -> np.ndarray:
    return np.array([sum(p[_INDEX[e]] for e in group) for group in groups])


def _symkl_legacy(p_dict: Mapping[str, float], q_dict: Mapping[str, float]) -> float:
    """The original formula, unchanged: eps-floored symmetric KL / 2.08, clamped."""
    eps = 1e-8

    def to_array(d: Mapping[str, float]) -> np.ndarray:
        arr = np.array([d.get(e, eps) for e in UNIFIED_EMOTIONS], dtype=np.float32) + eps
        return arr / arr.sum()

    p, q = to_array(p_dict), to_array(q_dict)
    sym = float((np.sum(p * np.log(p / q)) + np.sum(q * np.log(q / p))) / 2.0)
    return min(sym / _MAX_KL_8CLASS, 1.0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def pairwise_incongruence(
    *probability_sets: Mapping[str, float],
    supports: Optional[Sequence[Optional[Iterable[str]]]] = None,
    method: Optional[str] = None,
) -> Tuple[Dict[Tuple[int, int], float], str]:
    """
    Pairwise incongruence scores, keyed by (i, j) input positions with i < j.

    Returns (scores, method_used). method_used differs from the requested
    method only when jsd_shared falls back to jsd_valence3. Pairs involving a
    zero-mass distribution (no evidence) are left out.
    """
    method = method or DEFAULT_METHOD
    if method not in METHODS:
        raise ValueError(f"unknown incongruence method {method!r}; expected one of {METHODS}")
    if supports is not None and len(supports) != len(probability_sets):
        raise ValueError("supports must have one entry per probability set")

    vectors = [to_vector(probs) for probs in probability_sets]
    pairs = [(i, j) for i in range(len(vectors)) for j in range(i + 1, len(vectors))
             if vectors[i].sum() > 0 and vectors[j].sum() > 0]

    if method == "symkl_legacy":
        return {(i, j): _symkl_legacy(probability_sets[i], probability_sets[j]) for i, j in pairs}, method

    if method == "jsd_shared":
        masks = [support_mask(None if supports is None else supports[k]) for k in range(len(vectors))]
        scores = {}
        for i, j in pairs:
            shared = masks[i] & masks[j]
            p, q = vectors[i] * shared, vectors[j] * shared
            if p.sum() < _SHARED_MIN_MASS or q.sum() < _SHARED_MIN_MASS:
                continue
            scores[(i, j)] = jsd(p / p.sum(), q / q.sum())
        if scores or not pairs:
            return scores, method
        method = "jsd_valence3"

    if method == "js_blend":
        # Jensen-Shannon *distances* (sqrt of JSD, a metric that spreads small divergences):
        # mostly "is one signal distressed and the other not", plus "same emotion or not",
        # so happy vs surprised reads as mixed and happy vs sad as high disagreement.
        groups = _GROUPS["jsd_distress"]
        collapsed = [_collapse(v, groups) for v in vectors]
        full = [v / v.sum() for v in vectors]
        return {(i, j): min(1.0, _BLEND_DISTRESS * math.sqrt(jsd(collapsed[i], collapsed[j]))
                           + _BLEND_FULL * math.sqrt(jsd(full[i], full[j]))) for i, j in pairs}, method

    groups = _GROUPS[method]
    collapsed = [_collapse(v, groups) for v in vectors]
    return {(i, j): jsd(collapsed[i], collapsed[j]) for i, j in pairs}, method


def compute_incongruence(
    *probability_sets: Mapping[str, float],
    supports: Optional[Sequence[Optional[Iterable[str]]]] = None,
    method: Optional[str] = None,
) -> float:
    """
    Mean pairwise incongruence across two or more modality distributions.

    Args:
        *probability_sets: dicts mapping unified emotion -> probability.
        supports: optional, one entry per set: the unified emotions that set's
            model can output (None = all eight). Used by jsd_shared.
        method: one of METHODS; default from config (else "jsd_distress").

    Returns:
        Float in [0.0, 1.0]: 0.0 = aligned, 1.0 = maximally incongruent.
        0.0 when fewer than two sets carry any probability mass.
    """
    scores, _ = pairwise_incongruence(*probability_sets, supports=supports, method=method)
    return float(sum(scores.values()) / len(scores)) if scores else 0.0


def get_incongruence_label(score: Optional[float]) -> Tuple[str, str]:
    """
    Numeric incongruence score -> (label, hex colour). Thresholds come from
    config thresholds.incongruence_med / incongruence_high.
    """
    if score is None:
        return "INSUFFICIENT DATA", "#64748b"     # slate
    if score < INCONGRUENCE_MED:
        return "ALIGNED", "#22c55e"               # green
    if score < INCONGRUENCE_HIGH:
        return "MODERATE", "#f59e0b"              # amber
    return "HIGH DISAGREEMENT", "#ef4444"         # red


def valence(probabilities: Mapping[str, float]) -> float:
    """Signed valence in [-1, 1]: happy + 0.5 * calm - (sad + angry + fearful + disgusted)."""
    p = to_vector(probabilities)
    value = p[_INDEX["happy"]] + 0.5 * p[_INDEX["calm"]] - sum(p[_INDEX[e]] for e in NEGATIVE_EMOTIONS)
    return float(min(1.0, max(-1.0, value)))


__all__: List[str] = [
    "METHODS", "DEFAULT_METHOD", "INCONGRUENCE_MED", "INCONGRUENCE_HIGH",
    "compute_incongruence", "pairwise_incongruence", "get_incongruence_label",
    "valence", "jsd", "to_vector", "support_mask",
]
