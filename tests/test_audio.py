import numpy as np
from types import SimpleNamespace
from config.emotions import RAVDESS_LABELS, UNIFIED_EMOTIONS
from src.audio.inference import _label_map
from src.pipeline.model_status import describe_checkpoint, identify_checkpoint, resolve_local_dir
import torch
import pytest
from src.audio.emotion_model import build_wav2vec2_model
from config.emotions import RAVDESS_NUM_CLASSES

def test_wav2vec2_model_output_shape():
    model = build_wav2vec2_model(num_labels=RAVDESS_NUM_CLASSES, pretrained=False)
    model.eval()
    # Mock input_values shape (batch_size, sequence_length)
    dummy_input = torch.randn(2, 16000 * 3) 
    with torch.no_grad():
        output = model(dummy_input)
    assert output.logits.shape == (2, RAVDESS_NUM_CLASSES)


SUPERB_CONFIG = {"architectures": ["Wav2Vec2ForSequenceClassification"],
                 "id2label": {"0": "neu", "1": "hap", "2": "ang", "3": "sad"}}


def test_public_checkpoint_is_identified_from_config_and_reported_pretrained():
    assert identify_checkpoint(SUPERB_CONFIG) == "superb/wav2vec2-base-superb-er"
    assert describe_checkpoint(SUPERB_CONFIG, "/x", True) == (
        "pretrained", "superb/wav2vec2-base-superb-er (local copy)")
    custom = dict(SUPERB_CONFIG, id2label={str(i): name for i, name in enumerate(RAVDESS_LABELS)})
    assert identify_checkpoint(custom) is None
    assert describe_checkpoint(custom, "models/audio/mine", True) == ("trained", "models/audio/mine")
    assert identify_checkpoint({}) is None and identify_checkpoint(None) is None


def test_label_map_uses_checkpoint_names_and_index_order_for_generic_heads():
    superb = SimpleNamespace(id2label={0: "neu", 1: "hap", 2: "ang", 3: "sad"})
    assert _label_map(superb, RAVDESS_LABELS) == {0: "neutral", 1: "happy", 2: "angry", 3: "sad"}
    generic = SimpleNamespace(id2label={i: f"LABEL_{i}" for i in range(8)})
    assert _label_map(generic, RAVDESS_LABELS) == dict(enumerate(RAVDESS_LABELS))
    assert _label_map(SimpleNamespace(id2label={0: "LABEL_0"}), RAVDESS_LABELS) == {}


def test_local_audio_checkpoint_reports_four_supported_classes():
    import pytest
    path = "models/audio/wav2vec2_ravdess"
    if not resolve_local_dir(path):
        pytest.skip("local audio checkpoint not present")
    from src.audio.inference import AudioInference
    model = AudioInference(path)
    assert model.status.mode == "pretrained"
    assert model.status.loaded_source == "superb/wav2vec2-base-superb-er (local copy)"
    assert model.supported == ["neutral", "happy", "sad", "angry"]
    silent = model.predict(np.zeros(16000, dtype=np.float32))
    assert silent["available"] is False and silent["supported"] == model.supported
    t = np.arange(48000) / 16000
    voiced = (0.05 * (np.sin(2 * np.pi * 2.5 * t) > 0.2) * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    result = model.predict(voiced)
    assert list(result["probabilities"]) == UNIFIED_EMOTIONS
    assert all(result["probabilities"][e] == 0.0 for e in UNIFIED_EMOTIONS if e not in model.supported)
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-4
    assert 0.0 <= result["model_reliability"] <= 1.0
