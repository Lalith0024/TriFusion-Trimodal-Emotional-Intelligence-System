"""Pins the math of src/fusion/incongruence.py and support-aware fusion."""
import math

import numpy as np
import pytest

from config.emotions import FER2013_LABELS, UNIFIED_EMOTIONS
from src.fusion.incongruence import (
    METHODS, compute_incongruence, get_incongruence_label, jsd, pairwise_incongruence, valence,
)
from src.fusion.inference import FusionInference

JSD_METHODS = [m for m in METHODS if m.startswith("jsd_")]
AUDIO_4 = ["neutral", "happy", "angry", "sad"]          # superb/wav2vec2-base-superb-er classes


def peaked(emotion, peak, support=UNIFIED_EMOTIONS):
    """`peak` on one emotion, the rest spread evenly over the other supported classes."""
    rest = (1.0 - peak) / (len(support) - 1)
    return {e: (peak if e == emotion else rest if e in support else 0.0) for e in UNIFIED_EMOTIONS}


def one_hot(emotion):
    return {e: float(e == emotion) for e in UNIFIED_EMOTIONS}


def random_sets(rng, n, alpha=0.2, k=3):
    return [[dict(zip(UNIFIED_EMOTIONS, rng.dirichlet([alpha] * 8))) for _ in range(k)] for _ in range(n)]


# --- core properties -------------------------------------------------------

@pytest.mark.parametrize("method", JSD_METHODS)
def test_bounded_symmetric_and_zero_on_identity(method):
    rng = np.random.default_rng(1)
    for p, q, r in random_sets(rng, 300):
        score = compute_incongruence(p, q, r, method=method)
        assert 0.0 <= score <= 1.0
        assert compute_incongruence(p, q, method=method) == pytest.approx(compute_incongruence(q, p, method=method))
        assert compute_incongruence(p, p, p, method=method) == pytest.approx(0.0, abs=1e-12)


def test_jsd_reaches_exactly_one_on_disjoint_support():
    assert jsd(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)
    assert jsd(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0.0


@pytest.mark.parametrize("method", METHODS)
def test_degenerate_inputs_never_produce_nan(method):
    zeros = dict.fromkeys(UNIFIED_EMOTIONS, 0.0)
    junk = {"sad": float("nan"), "happy": -3.0, "angry": float("inf"), "bogus": 5.0}
    for args in [(zeros, zeros), (zeros, one_hot("sad")), ({}, one_hot("happy")), (junk, one_hot("sad")),
                 (one_hot("sad"),), ()]:
        score = compute_incongruence(*args, method=method)
        assert math.isfinite(score) and 0.0 <= score <= 1.0


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        compute_incongruence(one_hot("sad"), one_hot("sad"), method="nope")


# --- behaviour that matters for masking detection --------------------------

@pytest.mark.parametrize("method", JSD_METHODS)
def test_agreeing_modalities_with_different_supports_score_near_zero(method):
    vision = peaked("sad", 0.6, FER2013_LABELS)          # cannot output calm
    audio = peaked("sad", 0.6, AUDIO_4)                  # 4-class model
    text = peaked("sad", 0.6)
    supports = [FER2013_LABELS, AUDIO_4, UNIFIED_EMOTIONS]
    assert compute_incongruence(vision, audio, text, supports=supports, method=method) < 0.05
    # The legacy formula called this agreement MODERATE because of the structural zeros.
    assert compute_incongruence(vision, audio, text, method="symkl_legacy") >= 0.3


@pytest.mark.parametrize("method", JSD_METHODS)
def test_sad_face_with_happy_words_scores_high(method):
    assert compute_incongruence(peaked("sad", 0.85, FER2013_LABELS), peaked("happy", 0.85),
                                supports=[FER2013_LABELS, None], method=method) >= 0.5


def test_neutral_versus_happy_is_low_for_distress():
    assert compute_incongruence(peaked("neutral", 0.8), peaked("happy", 0.8), method="jsd_distress") < 0.05


def test_shared_skips_pairs_without_common_mass_and_falls_back():
    # Audio's only mass sits on a class vision cannot output -> pair skipped -> valence3 fallback.
    scores, used = pairwise_incongruence(one_hot("sad"), one_hot("calm"),
                                         supports=[FER2013_LABELS, ["calm"]], method="jsd_shared")
    assert used == "jsd_valence3" and list(scores) == [(0, 1)]


def test_random_peaky_distributions_no_longer_saturate():
    # Three Dirichlet(0.2) draws per trial, 2000 trials, seed 0 (the rates are also printed with -s).
    sets = random_sets(np.random.default_rng(0), 2000)
    rate = {m: float(np.mean([compute_incongruence(*s, method=m) >= 0.7 for s in sets])) for m in METHODS}
    print("share of random peaky triples scored >= 0.7:", rate)
    assert rate["symkl_legacy"] > 0.9                     # the flaw being fixed
    assert rate["jsd_distress"] < 0.01 and rate["jsd_valence3"] < 0.05


def test_labels_and_valence():
    assert get_incongruence_label(None)[0] == "INSUFFICIENT DATA"
    assert get_incongruence_label(0.0)[0] == "ALIGNED"
    assert get_incongruence_label(0.99)[0] == "HIGH DISAGREEMENT"
    assert valence(one_hot("happy")) == 1.0 and valence(one_hot("sad")) == -1.0
    assert valence(one_hot("calm")) == 0.5 and valence(one_hot("surprised")) == 0.0


# --- support-aware fusion ---------------------------------------------------

def modality(probabilities, **extra):
    return {"probabilities": probabilities, "available": True, "quality": 1.0,
            "model_reliability": 1.0, **extra}


def test_fusion_does_not_dilute_a_class_only_one_modality_can_express():
    fusion = FusionInference("unused")
    # Voice says calm; the face model has no calm class and the 4-class audio fallback neither.
    vision = modality(peaked("neutral", 0.5, FER2013_LABELS))
    audio = modality(peaked("neutral", 0.5, AUDIO_4), supported=AUDIO_4)
    text = modality(peaked("calm", 0.9))
    out = fusion.fuse(vision, audio, text)
    naive = (0.9) / 3                                       # text's calm averaged with two structural zeros
    assert out["fused_probabilities"]["calm"] > naive
    assert sum(out["fused_probabilities"].values()) == pytest.approx(1.0)
    # A class no active modality supports stays at 0.
    out = fusion.fuse(vision, audio, modality({}, available=False, quality=0.0))
    assert out["fused_probabilities"]["calm"] == 0.0


def test_fusion_excludes_unavailable_and_reports_detail():
    fusion = FusionInference("unused", method="jsd_distress")
    out = fusion.fuse(modality(peaked("sad", 0.9, FER2013_LABELS)),
                      {"available": False, "quality": 0.0, "probabilities": one_hot("happy")},
                      modality(peaked("happy", 0.9)))
    assert out["active_modalities"] == ["vision", "text"]
    assert set(out["valence"]) == {"vision", "text"}
    assert out["incongruence_method"] == "jsd_distress"
    assert out["incongruence_detail"]["max_pair"] == ["vision", "text"]
    assert out["incongruence_detail"]["direction"] == "text more positive than vision"
    assert out["incongruence_score"] == out["disagreement_score"] == out["incongruence_detail"]["max_pair_score"]
    assert out["incongruence_score"] > 0.5 and out["incongruence_label"] != "ALIGNED"


def test_fusion_treats_nan_quality_as_unusable():
    fusion = FusionInference("unused")
    out = fusion.fuse(modality(one_hot("sad"), quality=float("nan")), modality(one_hot("sad")),
                      modality({}, available=False))
    assert out["active_modalities"] == ["audio"] and "incongruence_detail" not in out


def test_js_blend_separates_same_mood_from_opposite_mood():
    from config.emotions import UNIFIED_EMOTIONS as E
    from src.fusion.incongruence import compute_incongruence, INCONGRUENCE_MED, INCONGRUENCE_HIGH

    def pk(d, p=0.75):
        x = {e: (1 - p) / 7 for e in E}; x[d] = p; return x
    same = compute_incongruence(pk("happy"), pk("happy"), method="js_blend")
    mood = compute_incongruence(pk("happy"), pk("surprised"), method="js_blend")
    clash = compute_incongruence(pk("happy"), pk("sad"), method="js_blend")
    assert same < 0.05
    assert INCONGRUENCE_MED <= mood < INCONGRUENCE_HIGH      # same mood, different emotion
    assert clash >= INCONGRUENCE_HIGH                         # face happy, voice sad
