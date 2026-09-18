from src.pipeline.smoothing import ProbabilitySmoother
from config.emotions import UNIFIED_EMOTIONS


def result(dominant, confidence):
    rest = (1.0 - confidence) / (len(UNIFIED_EMOTIONS) - 1)
    probabilities = {emotion: rest for emotion in UNIFIED_EMOTIONS}
    probabilities[dominant] = confidence
    return {"probabilities": probabilities, "dominant": dominant,
            "confidence": confidence, "available": True}


def test_one_weak_frame_does_not_flip_label():
    smoother = ProbabilitySmoother(alpha=0.25, switch_margin=0.08)
    assert smoother.apply(result("happy", 0.9))["dominant"] == "happy"
    assert smoother.apply(result("sad", 0.51))["dominant"] == "happy"


def test_unavailable_input_resets_history():
    smoother = ProbabilitySmoother()
    smoother.apply(result("happy", 0.9))
    smoother.apply({"available": False})
    assert smoother.apply(result("sad", 0.9))["dominant"] == "sad"
