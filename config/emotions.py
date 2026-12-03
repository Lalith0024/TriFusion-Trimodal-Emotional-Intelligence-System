# =============================================================================
# config/emotions.py
# Unified emotion label system across all three modalities.
# All modalities are ultimately mapped to this shared 8-class vocabulary
# so the fusion model always receives consistent, aligned inputs.
# =============================================================================

UNIFIED_EMOTIONS = [
    "neutral",
    "happy",
    "sad",
    "angry",
    "fearful",
    "surprised",
    "disgusted",
    "calm"
]

# ---------------------------------------------------------------------------
# FER2013 Vision mapping
# FER2013 has 7 classes — "calm" is absent so its probability from vision
# will be 0 unless added via weighted rounding.
# ---------------------------------------------------------------------------
FER2013_TO_UNIFIED = {
    0: "angry",      # Angry
    1: "disgusted",  # Disgust
    2: "fearful",    # Fear
    3: "happy",      # Happy
    4: "neutral",    # Neutral
    5: "sad",        # Sad
    6: "surprised",  # Surprise
    # NOTE: "calm" has near-zero prob from vision (not a FER2013 class)
}
FER2013_LABELS = ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"]
FER2013_NUM_CLASSES = 7

# ---------------------------------------------------------------------------
# RAVDESS Audio mapping
# RAVDESS 8 classes map cleanly onto the unified schema.
# ---------------------------------------------------------------------------
RAVDESS_TO_UNIFIED = {
    0: "neutral",
    1: "calm",
    2: "happy",
    3: "sad",
    4: "angry",
    5: "fearful",
    6: "disgusted",
    7: "surprised"
}
RAVDESS_LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgusted", "surprised"]
RAVDESS_NUM_CLASSES = 8

# Checkpoint label names -> unified label. Covers the public
# superb/wav2vec2-base-superb-er head (IEMOCAP: neu, hap, ang, sad) and the
# usual long forms. Unknown names are ignored, never guessed.
AUDIO_LABEL_ALIASES = {
    "neu": "neutral", "hap": "happy", "ang": "angry", "sad": "sad",
    "fear": "fearful", "disgust": "disgusted", "surprise": "surprised",
    **{label: label for label in UNIFIED_EMOTIONS},
}

# ---------------------------------------------------------------------------
# GoEmotions Text mapping
# GoEmotions has 27 fine-grained categories + neutral that collapse into the 8
# unified emotions. TextInference takes the MAX sigmoid score per unified group,
# so a group's size no longer decides the winner. Labels that describe
# attitude rather than a felt emotion go to neutral:
#   approval    - agreement ("okay", "sure"), not joy
#   desire      - wanting something; says nothing about valence
#   curiosity   - a question, not an emotion
#   confusion   - not knowing, not an affect
#   realization - noticing ("oh, I see"), not surprise
#   caring      - concern for someone else; not calm
# ---------------------------------------------------------------------------
GOEMOTIONS_TO_UNIFIED = {
    "admiration": "happy", "amusement": "happy", "approval": "neutral",
    "caring": "neutral",   "curiosity": "neutral", "desire": "neutral",
    "excitement": "happy", "gratitude": "happy",   "joy": "happy",
    "love": "happy",       "optimism": "happy",    "pride": "happy",
    "relief": "calm",      "anger": "angry",        "annoyance": "angry",
    "disapproval": "angry","disgust": "disgusted",  "embarrassment": "sad",
    "fear": "fearful",     "grief": "sad",          "nervousness": "fearful",
    "remorse": "sad",      "sadness": "sad",        "confusion": "neutral",
    "realization": "neutral", "surprise": "surprised", "neutral": "neutral",
    "disappointment": "sad",
}
TEXT_NUM_CLASSES = 8

# ---------------------------------------------------------------------------
# Wellness routing — maps dominant emotion → intervention tool name
# ---------------------------------------------------------------------------
EMOTION_TO_INTERVENTION = {
    "angry":     "grounding_technique",
    "fearful":   "breathing_exercise",
    "sad":       "affirmation_generator",
    "disgusted": "cognitive_reframe",
    "surprised": "grounding_technique",
    "neutral":   "affirmation_generator",
    "calm":      "positive_reinforcement",
    "happy":     "positive_reinforcement"
}

# Severity score used for escalation logic:
# 3 = highest urgency, 0 = no urgency
EMOTION_SEVERITY = {
    "fearful":   3,
    "sad":       2,
    "angry":     2,
    "disgusted": 1,
    "surprised": 1,
    "neutral":   0,
    "calm":      0,
    "happy":     0
}
