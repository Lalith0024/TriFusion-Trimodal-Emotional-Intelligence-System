from src.fusion.inference import FusionInference
from config.emotions import UNIFIED_EMOTIONS


def result(emotion, *, available=True, quality=1.0):
    probabilities = {name: 0.0 for name in UNIFIED_EMOTIONS}
    probabilities[emotion] = 1.0
    return {"probabilities": probabilities, "dominant": emotion, "confidence": 1.0,
            "available": available, "quality": quality}


def test_missing_modality_is_excluded_not_converted_to_neutral():
    fusion = FusionInference("unused")
    output = fusion.fuse(
        result("sad"), result("sad"), result("neutral", available=False, quality=0.0)
    )
    assert output["dominant_emotion"] == "sad"
    assert output["active_modalities"] == ["vision", "audio"]


def test_disagreement_needs_two_modalities():
    fusion = FusionInference("unused")
    missing = result("neutral", available=False, quality=0.0)
    output = fusion.fuse(result("happy"), missing, missing)
    assert output["status"] == "partial"
    assert output["incongruence_score"] is None
