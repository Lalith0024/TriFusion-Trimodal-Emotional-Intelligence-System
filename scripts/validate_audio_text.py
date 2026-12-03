"""Checks for the audio and text paths, run on local data (never copied).

    PYTHONPATH=. venv/bin/python scripts/validate_audio_text.py gate     # speech gate on RAVDESS + noise
    PYTHONPATH=. venv/bin/python scripts/validate_audio_text.py text     # text mapping on fixed sentences
    PYTHONPATH=. venv/bin/python scripts/validate_audio_text.py whisper  # transcriber on RAVDESS + noise

Needs data/raw/ravdess/Actor_XX/*.wav (third filename field = emotion, fifth =
statement: 01 "Kids are talking by the door", 02 "Dogs are sitting by the door").
Prints aggregates only.
"""

import glob
import os
import sys

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")
RAVDESS = sorted(glob.glob("data/raw/ravdess/Actor_*/*.wav"))
RATE = 16000


def _load(path):
    import librosa
    return librosa.load(path, sr=RATE)[0]


def negatives(seconds=3.0):
    rng = np.random.default_rng(0)
    n = int(RATE * seconds)
    t = np.arange(n) / RATE
    return {
        "digital silence": np.zeros(n, dtype=np.float32),
        "white noise rms 0.002": rng.normal(0, 0.002, n).astype(np.float32),
        "white noise rms 0.005": rng.normal(0, 0.005, n).astype(np.float32),
        "50 Hz hum amp 0.05": (0.05 * np.sin(2 * np.pi * 50 * t)).astype(np.float32),
        "noise 0.005 + 50 Hz hum 0.02": (rng.normal(0, 0.005, n)
                                          + 0.02 * np.sin(2 * np.pi * 50 * t)).astype(np.float32),
    }


def gate():
    import librosa
    from src.pipeline.result_contract import audio_quality
    speech, old_rule, low_quality, actors = 0, 0, 0, set()
    trimmed_speech, voiced = 0, []
    for path in RAVDESS:
        y = _load(path)
        q = audio_quality(y)
        voiced.append(q["voiced_ratio"])
        if q["status"] != "silence":
            speech += 1
            actors.add(path.split("/")[-2])
            low_quality += q["quality"] < 0.25
        old_rule += float(np.sqrt(np.mean(np.square(y)))) < 0.008
        # The same clip with leading/trailing silence removed: continuous speech.
        core = librosa.effects.trim(y, top_db=30)[0][:3 * RATE]
        trimmed_speech += audio_quality(core)["status"] != "silence"
    n = len(RAVDESS)
    print(f"RAVDESS clips: {n} ({len({p.split('/')[-2] for p in RAVDESS})} actors)")
    print(f"  speech (new gate):        {speech}/{n} = {speech / max(n, 1):.3f}  actors with speech: {len(actors)}")
    print(f"  of which quality < 0.25:  {low_quality}")
    print(f"  speech, silence trimmed:  {trimmed_speech}/{n}")
    print(f"  rejected by old rms<0.008 rule: {old_rule}/{n}")
    print(f"  voiced_ratio p5/p50: {np.percentile(voiced, 5):.3f} / {np.percentile(voiced, 50):.3f}")
    for name, wave in negatives().items():
        q = audio_quality(wave)
        print(f"  {name:30s} status={q['status']:8s} voiced_ratio={q['voiced_ratio']}")


TEXT_CASES = [
    # (sentence, expected dominant or None, must not be)
    ("I'm fine.", None, "happy"),
    ("Okay.", None, "happy"),
    ("I just want to be left alone.", None, "happy"),
    ("Sure, whatever.", None, "happy"),
    ("Fine, let's do it.", None, "happy"),
    ("I guess so.", None, "happy"),
    ("Yeah.", None, "happy"),
    ("Kids are talking by the door.", "neutral", None),
    ("Can you pass me the file?", "neutral", None),
    ("I don't know.", "neutral", None),
    ("I am so happy today, this is wonderful!", "happy", None),
    ("Thank you so much, I really appreciate it.", "happy", None),
    ("I feel so sad and lonely.", "sad", None),
    ("I miss her so much it hurts.", "sad", None),
    ("I am furious with you!", "angry", None),
    ("Stop yelling at me, you idiot!", "angry", None),
    ("I'm terrified of what might happen.", "fearful", None),
    ("Wow, I did not expect that at all!", "surprised", None),
    ("That is absolutely disgusting.", "disgusted", None),
    ("That is gross.", "disgusted", None),
]


def text():
    from src.text.inference import TextInference
    model = TextInference(os.getenv("TEXT_MODEL_PATH", "models/text/roberta_goemotions"))
    passed = 0
    for sentence, expected, forbidden in TEXT_CASES:
        result = model.predict(sentence)
        ok = (expected is None or result["dominant"] == expected) and result["dominant"] != forbidden
        passed += ok
        print(f"  {'ok ' if ok else 'BAD'} {sentence!r:48} -> {result['dominant']:9s} {result['confidence']:.2f}")
    print(f"text cases passed: {passed}/{len(TEXT_CASES)}")


def whisper_check():
    import time
    from src.text.transcriber import Transcriber
    model = Transcriber("tiny")
    expected = {"01": "kids are talking by the door", "02": "dogs are sitting by the door"}
    picks = []
    for statement in ("01", "02"):
        clips = [p for p in RAVDESS if os.path.basename(p).split("-")[4] == statement]
        picks += clips[::max(1, len(clips) // 5)][:5]
    exact, times = 0, []
    for path in picks:
        started = time.perf_counter()
        out = model.transcribe(_load(path))
        times.append((time.perf_counter() - started) * 1000)
        norm = "".join(c for c in out.lower() if c.isalpha() or c == " ").strip()
        exact += norm == expected[os.path.basename(path).split("-")[4]]
    print(f"RAVDESS clips transcribed exactly: {exact}/{len(picks)}  median latency {np.median(times):.0f} ms")
    for name, wave in negatives().items():
        print(f"  {name:30s} transcript chars={len(model.transcribe(wave))}")


if __name__ == "__main__":
    import torch
    torch.set_num_threads(4)
    {"gate": gate, "text": text, "whisper": whisper_check}[sys.argv[1] if len(sys.argv) > 1 else "gate"]()
