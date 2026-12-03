import pytest
from config.emotions import GOEMOTIONS_TO_UNIFIED, UNIFIED_EMOTIONS
from src.pipeline.model_status import resolve_local_dir
from src.text.inference import group_scores
from src.text.transcriber import keep_segment
import torch
from transformers import RobertaForSequenceClassification
from src.text.emotion_model import build_roberta_model
from config.emotions import TEXT_NUM_CLASSES

def test_roberta_model_output_shape():
    model = build_roberta_model(num_labels=TEXT_NUM_CLASSES, pretrained=False)
    model.eval()
    
    # Mock input tensor shape (batch_size, sequence_length)
    dummy_input = torch.randint(0, 50000, (2, 32))
    
    with torch.no_grad():
        output = model(input_ids=dummy_input)
        
    assert output.logits.shape == (2, TEXT_NUM_CLASSES)


TEXT_MODEL_DIR = "models/text/roberta_goemotions"


def test_grouping_takes_the_max_per_group_so_happy_cannot_win_by_count():
    # A flat "I'm fine."-like profile: approval highest, many weak positive labels.
    scores = {label: 0.05 for label in GOEMOTIONS_TO_UNIFIED}
    scores.update({"approval": 0.5, "neutral": 0.2})
    probs = group_scores(scores)
    assert list(probs) == UNIFIED_EMOTIONS
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert max(probs, key=probs.get) == "neutral"
    assert group_scores({}) == {e: (1.0 if e == "neutral" else 0.0) for e in UNIFIED_EMOTIONS}


@pytest.mark.parametrize("label", ["approval", "desire", "curiosity"])
def test_attitude_labels_are_neutral(label):
    assert GOEMOTIONS_TO_UNIFIED[label] == "neutral"


TEXT_CASES = [  # mirrored in scripts/validate_audio_text.py
    ("I'm fine.", None), ("Okay.", None), ("I just want to be left alone.", None),
    ("Sure, whatever.", None), ("Fine, let's do it.", None), ("I guess so.", None), ("Yeah.", None),
    ("Kids are talking by the door.", "neutral"), ("Can you pass me the file?", "neutral"),
    ("I don't know.", "neutral"),
    ("I am so happy today, this is wonderful!", "happy"),
    ("Thank you so much, I really appreciate it.", "happy"),
    ("I feel so sad and lonely.", "sad"), ("I miss her so much it hurts.", "sad"),
    ("I am furious with you!", "angry"), ("Stop yelling at me, you idiot!", "angry"),
    ("I'm terrified of what might happen.", "fearful"),
    ("Wow, I did not expect that at all!", "surprised"),
    ("That is absolutely disgusting.", "disgusted"), ("That is gross.", "disgusted"),
]


@pytest.fixture(scope="module")
def text_model():
    if not resolve_local_dir(TEXT_MODEL_DIR):
        pytest.skip("local text checkpoint not present")
    from src.text.inference import TextInference
    return TextInference(TEXT_MODEL_DIR)


def test_text_model_is_reported_as_pretrained(text_model):
    status = text_model.status
    assert status.mode == "pretrained"
    assert status.loaded_source == "SamLowe/roberta-base-go_emotions (local copy)"


@pytest.mark.parametrize("sentence,expected", TEXT_CASES)
def test_sentence_table(text_model, sentence, expected):
    result = text_model.predict(sentence)
    assert list(result["probabilities"]) == UNIFIED_EMOTIONS
    assert result["supported"] == UNIFIED_EMOTIONS
    if expected is None:
        assert result["dominant"] != "happy"      # flat or ambiguous: never happy
    else:
        assert result["dominant"] == expected


def test_empty_text_result_carries_supported(text_model):
    result = text_model.predict(" ")
    assert result["available"] is False and result["supported"] == UNIFIED_EMOTIONS


@pytest.mark.parametrize("segment,keep", [
    ({"text": " Kids are talking by the door.", "no_speech_prob": 0.1, "avg_logprob": -0.6, "compression_ratio": 0.8}, True),
    ({"text": " Thank you.", "no_speech_prob": 0.1, "avg_logprob": -0.7, "compression_ratio": 0.6}, True),
    ({"text": " Thank you.", "no_speech_prob": 0.5, "avg_logprob": -0.3, "compression_ratio": 0.6}, False),
    ({"text": " Hello there.", "no_speech_prob": 0.7, "avg_logprob": -0.2, "compression_ratio": 0.8}, False),
    ({"text": " Something.", "no_speech_prob": 0.1, "avg_logprob": -1.5, "compression_ratio": 0.8}, False),
    ({"text": " you you you you", "no_speech_prob": 0.1, "avg_logprob": -0.2, "compression_ratio": 3.0}, False),
    ({"text": "  ", "no_speech_prob": 0.0, "avg_logprob": 0.0, "compression_ratio": 0.0}, False),
])
def test_transcriber_segment_guards(segment, keep):
    assert keep_segment(segment) is keep
