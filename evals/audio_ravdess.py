"""
evals/audio_ravdess.py
──────────────────────
The project's AudioInference, exactly as it loads today, on ALL RAVDESS speech
clips (24 actors, 1440 clips).

This is a ZERO-SHOT CROSS-CORPUS evaluation of a public checkpoint: the model
(superb/wav2vec2-base-superb-er, 4 classes neu/hap/ang/sad) was trained by its
authors on IEMOCAP and was not trained or fine-tuned on RAVDESS by this project.

Each clip is read with soundfile, downmixed and resampled to 16 kHz with the
project's to_mono_16k (src/pipeline/result_contract.py), then scored twice:
  * "as_loaded": AudioInference.predict() (speech gate + the feature extractor
    the loader returns + model). Clips the gate rejects as silence are still
    scored by the same processor and model so every clip has a vector.
  * "public_preprocessing": the same model fed the raw 16 kHz waveform, i.e.
    the public checkpoint's own preprocessor_config.json (do_normalize: false).
    This is a diagnostic: in transformers 5.x a stale processor_config.json in
    the local model folder (do_normalize: true) overrides that file, so the
    live path z-normalises every clip, which drives predictions to "angry".
The speech gate is reported separately.

RAVDESS filename fields: modality-channel-EMOTION-intensity-statement-repetition-actor;
emotion 01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust,
08 surprised. Odd actors are male, even actors female.

Usage (repo root):  PYTHONPATH=. venv/bin/python evals/audio_ravdess.py
Writes evals/results/audio_ravdess.json and evals/cache/audio_ravdess.npz
(probs = as_loaded, probs_public_preprocessing = diagnostic).
"""

from evals.common import (REPO_ROOT, argmax_labels, classification_report, command, progress, setup,
                          write_cache, write_results)

import glob
import os
import time
from collections import Counter

import numpy as np
import soundfile as sf
import torch

from config.emotions import UNIFIED_EMOTIONS
from src.audio.inference import AudioInference
from src.pipeline.result_contract import audio_quality, normalize_audio, to_mono_16k

NAME = "audio_ravdess"
DATA_ROOT = os.path.join(REPO_ROOT, "data/raw/ravdess")
MODEL_PATH = os.getenv("AUDIO_MODEL_PATH", "models/audio/wav2vec2_ravdess")  # same default as the pipeline
RAVDESS_CODE = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad",
                "05": "angry", "06": "fearful", "07": "disgusted", "08": "surprised"}
UNSUPPORTED_CANDIDATES = ("calm", "fearful", "disgusted", "surprised")


def parse_name(path: str) -> dict:
    fields = os.path.basename(path)[:-4].split("-")
    return {"emotion": RAVDESS_CODE[fields[2]], "intensity": "strong" if fields[3] == "02" else "normal",
            "actor": int(fields[6])}


def load_16k(path: str) -> np.ndarray:
    samples, rate = sf.read(path, dtype="float32", always_2d=True)  # (frames, channels)
    return to_mono_16k(samples.reshape(-1), rate, channels=samples.shape[1])


def model_probs(engine: AudioInference, waveform: np.ndarray, use_processor: bool = True) -> np.ndarray:
    """The model step of AudioInference.predict without the speech gate.
    use_processor=False feeds the raw waveform (the public checkpoint's do_normalize: false)."""
    waveform = normalize_audio(waveform)
    if use_processor:
        inputs = engine.processor(waveform, sampling_rate=16000, return_tensors="pt", padding=True)
    else:
        inputs = {"input_values": torch.from_numpy(waveform)[None]}
    with torch.inference_mode():
        logits = engine.model(**{k: v.to(engine.device) for k, v in inputs.items()}).logits
    probs = torch.softmax(logits, dim=-1).reshape(-1).cpu().numpy()
    out = np.zeros(len(UNIFIED_EMOTIONS), dtype=np.float32)
    for index, unified in engine.label_map.items():
        out[UNIFIED_EMOTIONS.index(unified)] += float(probs[index])
    return out


def accuracy_by(groups, gold, pred) -> dict:
    out = {}
    for key in sorted(set(groups)):
        idx = [i for i, g in enumerate(groups) if g == key]
        out[str(key)] = {"n": len(idx), "accuracy": round(float(np.mean([gold[i] == pred[i] for i in idx])), 4)}
    return out


def analyse(probs, meta, gate_pass, supported) -> dict:
    """Supported-class metrics, unsupported-emotion behaviour and per-actor spread."""
    gold = [m["emotion"] for m in meta]
    pred = argmax_labels(probs, supported)
    shared = set(supported)
    out = {}
    for name, relabel in (("excluding_calm", {}), ("calm_as_neutral", {"calm": "neutral"})):
        idx = [i for i in range(len(meta)) if relabel.get(gold[i], gold[i]) in shared]
        g, p = [relabel.get(gold[i], gold[i]) for i in idx], [pred[i] for i in idx]
        gated = [k for k, i in enumerate(idx) if gate_pass[i]]
        out[name] = {
            "all_clips": classification_report(g, p, supported),
            "gate_passed_only": classification_report([g[k] for k in gated], [p[k] for k in gated], supported),
            "by_intensity": accuracy_by([meta[i]["intensity"] for i in idx], g, p),
            "by_sex": accuracy_by(["male" if meta[i]["actor"] % 2 else "female" for i in idx], g, p),
        }

    idx = [i for i in range(len(meta)) if gold[i] in shared]
    per_actor = accuracy_by([meta[i]["actor"] for i in idx], [gold[i] for i in idx], [pred[i] for i in idx])
    actor_acc = np.array([v["accuracy"] for v in per_actor.values()])
    out["per_actor_excluding_calm"] = {
        "accuracy_mean": round(float(actor_acc.mean()), 4),
        "accuracy_std": round(float(actor_acc.std(ddof=1)), 4),
        "accuracy_min": round(float(actor_acc.min()), 4),
        "accuracy_max": round(float(actor_acc.max()), 4),
        "actors": per_actor,
    }

    out["unsupported_emotions"] = {}
    for emotion in [e for e in UNSUPPORTED_CANDIDATES if e not in shared]:
        rows = [i for i in range(len(meta)) if gold[i] == emotion]
        counts = Counter(pred[i] for i in rows)
        out["unsupported_emotions"][emotion] = {
            "n": len(rows),
            "predicted_share": {e: round(counts.get(e, 0) / len(rows), 4) for e in supported},
            "mean_probability": {e: round(float(probs[rows, UNIFIED_EMOTIONS.index(e)].mean()), 4)
                                 for e in supported},
            "mean_top_confidence": round(float(probs[rows].max(axis=1).mean()), 4),
        }
    out["predicted_share_all_clips"] = {e: round(pred.count(e) / len(pred), 4) for e in supported}
    return out


def main():
    setup()
    paths = sorted(glob.glob(os.path.join(DATA_ROOT, "Actor_*", "*.wav")))
    meta = [parse_name(p) for p in paths]
    engine = AudioInference(MODEL_PATH)
    supported = list(engine.supported)
    do_normalize = bool(getattr(engine.processor, "do_normalize", False))
    print(f"[audio] {len(paths)} RAVDESS clips; model {engine.status.loaded_source} "
          f"(mode={engine.status.mode}), supported={supported}, processor do_normalize={do_normalize}", flush=True)

    probs = np.zeros((len(paths), len(UNIFIED_EMOTIONS)), dtype=np.float32)
    probs_public = np.zeros_like(probs)
    gate_status, quality, available = [], np.zeros(len(paths), np.float32), np.zeros(len(paths), bool)
    max_diff = 0.0
    started = time.perf_counter()
    for i, path in enumerate(paths):
        wave = load_16k(path)
        result = engine.predict(wave, 16000)
        gate = result.get("input_quality") or audio_quality(normalize_audio(wave), 16000)
        gate_status.append(gate["status"])
        quality[i] = float(result.get("quality", 0.0))
        available[i] = bool(result["available"])
        if gate["status"] == "silence":
            probs[i] = model_probs(engine, wave)
        else:
            probs[i] = [result["probabilities"][e] for e in UNIFIED_EMOTIONS]
            if i % 50 == 0:  # check model_probs reproduces predict() exactly
                max_diff = max(max_diff, float(np.abs(model_probs(engine, wave) - probs[i]).max()))
        probs_public[i] = model_probs(engine, wave, use_processor=False)
        progress(i + 1, len(paths), "audio")
    elapsed = time.perf_counter() - started
    assert max_diff < 1e-4, f"model_probs diverges from predict(): {max_diff}"

    gold = [m["emotion"] for m in meta]
    gate_pass = np.array([s != "silence" for s in gate_status])
    as_loaded = analyse(probs, meta, gate_pass, supported)
    public = analyse(probs_public, meta, gate_pass, supported)

    silence = [i for i, s in enumerate(gate_status) if s == "silence"]
    write_cache(NAME, ids=[os.path.relpath(p, DATA_ROOT) for p in paths], gold=gold, probs=probs,
                probs_public_preprocessing=probs_public, available=available, supported=supported,
                gate_status=gate_status, quality=quality, actor=[m["actor"] for m in meta],
                intensity=[m["intensity"] for m in meta])
    path = write_results(NAME, {
        "evaluation": ("Audio: ZERO-SHOT CROSS-CORPUS evaluation of a public IEMOCAP-trained checkpoint "
                       "(not trained or fine-tuned by this project) on RAVDESS speech"),
        "command": command("audio_ravdess.py"),
        "protocol": {
            "dataset": "RAVDESS speech, all 24 actors, all 1440 clips (data/raw/ravdess)",
            "model": {"requested": MODEL_PATH, **engine.status.to_dict(),
                      "id2label": {str(k): v for k, v in engine.model.config.id2label.items()},
                      "processor_do_normalize_as_loaded": do_normalize},
            "provenance_note": ("Today's audit found the local weights tensor-identical to the public "
                                "checkpoint superb/wav2vec2-base-superb-er (trained on IEMOCAP)."),
            "input": "soundfile float32 -> src.pipeline.result_contract.to_mono_16k (resample_poly)",
            "as_loaded": "AudioInference.predict (feature extractor exactly as the loader returns it); "
                         "gate-rejected clips scored with the same processor and model",
            "public_preprocessing": "same model, raw 16 kHz waveform as input_values (the public "
                                    "checkpoint's preprocessor_config.json: do_normalize false)",
            "prediction": f"argmax over the classes the model supports: {supported}",
            "speech_gate": "src.pipeline.result_contract.audio_quality (status 'silence' = rejected)",
            "seed": 0,
        },
        "n": len(paths),
        "as_loaded": as_loaded,
        "public_preprocessing": public,
        "speech_gate": {
            "n": len(paths),
            "rejected_as_silence": len(silence),
            "rejected_fraction": round(len(silence) / len(paths), 4),
            "not_available_fraction": round(float(1 - available.mean()), 4),
            "status_counts": dict(Counter(gate_status)),
            "rejected_by_emotion": {e: sum(1 for i in silence if gold[i] == e) for e in RAVDESS_CODE.values()},
        },
        "runtime_s": round(elapsed, 1),
        "cache": f"evals/cache/{NAME}.npz",
    })
    for label, block in (("as_loaded", as_loaded), ("public_preprocessing", public)):
        r = block["excluding_calm"]["all_clips"]
        print(f"[audio] {label}: 4-class excl. calm n={r['n']} accuracy={r['accuracy']} "
              f"macro_f1={r['macro_f1']}", flush=True)
    print(f"[audio] gate rejects {len(silence)}/{len(paths)} ({elapsed:.0f}s) -> {path}", flush=True)


if __name__ == "__main__":
    main()
