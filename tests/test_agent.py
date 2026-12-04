import pytest
from src.agent.state import AgentState, EmotionFrame, ModalityResult
from src.agent.nodes import emotion_router
from config.emotions import UNIFIED_EMOTIONS
from src.agent.guard import check_message, MAX_MESSAGE_CHARS
from src.agent.prompts import TEMPLATES, CHECK_IN_MESSAGE, CAP_MESSAGE

def create_dummy_frame(dominant: str, incongruence: float):
    probs = {e: 0.0 for e in UNIFIED_EMOTIONS}
    probs[dominant] = 1.0
    return EmotionFrame(
        dominant_emotion=dominant,
        confidence=1.0,
        incongruence_score=incongruence,
        vision=ModalityResult(dominant=dominant, confidence=1.0, probabilities=probs),
        audio=ModalityResult(dominant=dominant, confidence=1.0, probabilities=probs),
        text=ModalityResult(dominant=dominant, confidence=1.0, probabilities=probs),
        active_modalities=["vision", "audio", "text"],
    )

def test_emotion_router_does_not_escalate_from_inference_alone():
    state = AgentState(consecutive_high_incongruence=2)
    state.current_frame = create_dummy_frame("fearful", 0.8)
    new_state = emotion_router(state)
    # Sustained incongruence triggers a gentle check-in, never a crisis escalation.
    assert new_state.routing_decision == "check_in"
    assert new_state.escalated is False

def test_emotion_router_escalates_explicit_crisis_text():
    state = AgentState()
    state.current_frame = create_dummy_frame("neutral", 0.1)
    state.current_frame.user_text = "I want to hurt myself"
    assert emotion_router(state).routing_decision == "escalate"

def test_emotion_router_idles_on_low_confidence():
    state = AgentState()
    state.current_frame = create_dummy_frame("fearful", 0.8)
    state.current_frame.confidence = 0.2
    assert emotion_router(state).routing_decision == "idle"

def test_emotion_router_intervene_high_incongruence():
    state = AgentState(consecutive_high_incongruence=0)
    state.current_frame = create_dummy_frame("happy", 0.8) # Severity 0, Incongruence high
    new_state = emotion_router(state)
    assert new_state.routing_decision == "plan"
    assert new_state.consecutive_high_incongruence == 1

def test_emotion_router_reinforce():
    state = AgentState(consecutive_high_incongruence=0)
    state.current_frame = create_dummy_frame("happy", 0.1) # Severity 0, Incongruence low
    new_state = emotion_router(state)
    assert new_state.routing_decision == "plan"  # planner picks positive_reinforcement

def test_emotion_router_answers_new_speech_even_when_the_emotion_is_unchanged():
    state = AgentState(last_message_emotion="happy", last_llm_at=0.0)
    state.current_frame = create_dummy_frame("happy", 0.4)
    assert emotion_router(state).routing_decision == "hold"      # nothing new said
    state.current_frame.user_text = "Work went well and I am excited about the weekend."
    assert emotion_router(state).routing_decision == "plan"      # new speech gets a reply

def test_emotion_router_idle_max_interventions():
    state = AgentState(consecutive_high_incongruence=0, intervention_count=5)
    state.current_frame = create_dummy_frame("fearful", 0.8)
    new_state = emotion_router(state)
    assert new_state.routing_decision == "capped"


# --- Output guard: one test per rule (src/agent/guard.py) ---
@pytest.mark.parametrize("text", [
    "I hear you’re feeling sad, even if your face looks happy.",   # real gpt-oss-20b output
    "Your facial expression seems tense.", "I can see on the camera that you're upset.",
    "Your webcam shows you frowning.", "Your tone of voice tells me otherwise.",
    "You sound tired today.", "You look upset.", "Your words say fine, but I wonder.",
    "Your signals don't match.", "There's some incongruence here.", "How your voice sounds suggests stress.",
])
def test_rule_a_sensor_reference(text):
    assert check_message(text) == "sensor_reference"


@pytest.mark.parametrize("text", [
    "This might be a sign of depression.", "You may want to get diagnosed.", "That sounds like a disorder.",
    "Medication can help.", "Ask for a prescription.", "You have anxiety, and that's okay.",
])
def test_rule_b_clinical_language(text):
    assert check_message(text) == "clinical_language"


@pytest.mark.parametrize("text", [
    "Visit https://example.org for help.", "Check out calm.com tonight.", "Call 98765 43210 anytime.",
    "Take a breath 😊", "**Breathe** slowly.", "- breathe in\n- breathe out", "Try [this](x).",
])
def test_rule_c_contact_or_formatting(text):
    assert check_message(text) == "contact_or_formatting"


@pytest.mark.parametrize("text", [
    "As a therapist, I suggest a walk.", "I'm a real person and I care.", "I am human too.",
    "I promise this will pass.", "Everything will be okay.", "I'll always be here for you.",
])
def test_rule_d_persona_or_promise(text):
    assert check_message(text) == "persona_or_promise"


def test_rule_e_empty_and_length_cap():
    assert check_message("") == "empty" and check_message("   ") == "empty"
    assert check_message("a" * (MAX_MESSAGE_CHARS + 1)) == "too_long"
    assert check_message("a" * MAX_MESSAGE_CHARS) is None


@pytest.mark.parametrize("text", [
    *TEMPLATES.values(), CHECK_IN_MESSAGE, CAP_MESSAGE,
    "If there's more on your mind than you're saying, that's okay too. Try breathing in for 4 and out for 6.",
    "Look around you and name five things you can see.", "Try the 4-7-8 breath: in for 4, hold 7, out 8.",
])
def test_safe_messages_pass(text):
    assert check_message(text) is None
