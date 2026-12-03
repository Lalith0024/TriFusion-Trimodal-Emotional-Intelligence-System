"""
evals/text_goemotions.py
────────────────────────
The project's TextInference (public checkpoint SamLowe/roberta-base-go_emotions,
used as-is) on the GoEmotions test split, scored in the project's unified
8-class space.

Data: hub dataset "google-research-datasets/go_emotions", config "simplified",
split "test" (5427 rows), cached under evals/cache/hf. If the hub is
unreachable the script falls back to data/test.tsv from the google-research
GitHub repository (same split) and records that in the result file.

Protocol:
  * keep single-label examples only (exactly one of the 28 labels);
  * gold = GOEMOTIONS_TO_UNIFIED[label] (config/emotions.py);
  * prediction = argmax of TextInference.predict(text)["probabilities"];
  * valence: positive = happy, calm; negative = sad, angry, fearful, disgusted;
    neutral = neutral, surprised (GoEmotions itself lists surprise as ambiguous).

Note: the checkpoint was trained on the GoEmotions train split, so this is an
in-domain test of the public model plus this project's label mapping.

Usage (repo root):  PYTHONPATH=. venv/bin/python evals/text_goemotions.py
Writes evals/results/text_goemotions.json and evals/cache/text_goemotions.npz.
"""

from evals.common import (CACHE_DIR, argmax_labels, classification_report, command, progress, setup,
                          write_cache, write_results)

import csv
import io
import os
import time
import urllib.request

import numpy as np

from config.emotions import GOEMOTIONS_TO_UNIFIED, UNIFIED_EMOTIONS
from src.text.inference import TextInference

NAME = "text_goemotions"
MODEL_PATH = os.getenv("TEXT_MODEL_PATH", "models/text/roberta_goemotions")  # same default as the pipeline
HF_DATASET, HF_CONFIG, HF_SPLIT = "google-research-datasets/go_emotions", "simplified", "test"
GITHUB_BASE = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
VALENCE = {"happy": "positive", "calm": "positive", "sad": "negative", "angry": "negative",
           "fearful": "negative", "disgusted": "negative", "neutral": "neutral", "surprised": "neutral"}


def load_split():
    """[(id, text, [label names])], source description."""
    try:
        from datasets import load_dataset
        data = load_dataset(HF_DATASET, HF_CONFIG, split=HF_SPLIT, cache_dir=os.path.join(CACHE_DIR, "hf"))
        names = data.features["labels"].feature.names
        rows = [(r["id"], r["text"], [names[k] for k in r["labels"]]) for r in data]
        return rows, f"Hugging Face hub: {HF_DATASET} (config {HF_CONFIG}, split {HF_SPLIT})"
    except Exception as error:  # hub unreachable: same split from the GitHub repo
        print(f"[text] hub load failed ({type(error).__name__}); using GitHub TSV", flush=True)
        def fetch(name):
            with urllib.request.urlopen(GITHUB_BASE + name, timeout=60) as response:
                return response.read().decode("utf-8")
        names = fetch("emotions.txt").split()
        rows = [(r[2], r[0], [names[int(k)] for k in r[1].split(",")])
                for r in csv.reader(io.StringIO(fetch("test.tsv")), delimiter="\t", quoting=csv.QUOTE_NONE)]
        return rows, f"GitHub fallback: {GITHUB_BASE}test.tsv"


def main():
    setup()
    rows, source = load_split()
    single = [(i, t, labels[0]) for i, t, labels in rows if len(labels) == 1]
    unmapped = sorted({label for _, _, label in single if label not in GOEMOTIONS_TO_UNIFIED})
    assert not unmapped, f"labels missing from GOEMOTIONS_TO_UNIFIED: {unmapped}"
    engine = TextInference(MODEL_PATH)
    print(f"[text] {len(rows)} test rows, {len(single)} single-label; model {engine.status.loaded_source} "
          f"(mode={engine.status.mode})", flush=True)

    probs = np.zeros((len(single), len(UNIFIED_EMOTIONS)), dtype=np.float32)
    available = np.zeros(len(single), bool)
    started = time.perf_counter()
    for k, (_, text, _) in enumerate(single):
        result = engine.predict(text)
        probs[k] = [result["probabilities"][e] for e in UNIFIED_EMOTIONS]
        available[k] = bool(result["available"])
        progress(k + 1, len(single), "text")
    elapsed = time.perf_counter() - started

    gold = [GOEMOTIONS_TO_UNIFIED[label] for _, _, label in single]
    pred = argmax_labels(probs)
    report = classification_report(gold, pred, UNIFIED_EMOTIONS)
    valence_labels = ["negative", "neutral", "positive"]
    valence = classification_report([VALENCE[g] for g in gold], [VALENCE[p] for p in pred], valence_labels)

    fine = {}
    for label in sorted({l for _, _, l in single}):
        idx = [k for k, (_, _, l) in enumerate(single) if l == label]
        fine[label] = {"n": len(idx), "maps_to": GOEMOTIONS_TO_UNIFIED[label],
                       "accuracy": round(float(np.mean([pred[k] == gold[k] for k in idx])), 4)}

    write_cache(NAME, ids=[i for i, _, _ in single], gold=gold, probs=probs, available=available,
                supported=list(engine.supported), goemotions_label=[l for _, _, l in single])
    path = write_results(NAME, {
        "evaluation": "Text: public GoEmotions checkpoint used as-is, scored in the unified 8-class space",
        "command": command("text_goemotions.py"),
        "protocol": {
            "dataset": source,
            "rows_in_split": len(rows),
            "filter": "single-label examples only",
            "gold_mapping": "config/emotions.py GOEMOTIONS_TO_UNIFIED",
            "model": {"requested": MODEL_PATH, **engine.status.to_dict()},
            "prediction": "argmax of TextInference.predict(text)['probabilities'] "
                          "(max sigmoid per unified group, normalised)",
            "valence_mapping": VALENCE,
            "caveat": "the checkpoint was trained on the GoEmotions train split: in-domain test",
            "seed": 0,
        },
        "n": len(single),
        "metrics": report,
        "valence_metrics": valence,
        "accuracy_by_goemotions_label": fine,
        "runtime_s": round(elapsed, 1),
        "cache": f"evals/cache/{NAME}.npz",
    })
    print(f"[text] n={len(single)} accuracy={report['accuracy']} macro_f1={report['macro_f1']} "
          f"valence_accuracy={valence['accuracy']} ({elapsed:.0f}s) -> {path}", flush=True)


if __name__ == "__main__":
    main()
