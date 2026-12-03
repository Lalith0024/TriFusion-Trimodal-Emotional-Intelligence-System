"""
evals/common.py
───────────────
Small helpers shared by the unimodal evaluation scripts: thread caps, fixed
seeds, classification metrics, and writing results / per-sample caches.

Nothing here runs a model. Results go to evals/results/<name>.json (tracked);
per-sample outputs go to evals/cache/<name>.npz (gitignored) so the fusion
evaluation can reuse them without re-running any model.
"""

import hashlib
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from config.emotions import UNIFIED_EMOTIONS

EVALS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EVALS_DIR)
RESULTS_DIR = os.path.join(EVALS_DIR, "results")
CACHE_DIR = os.path.join(EVALS_DIR, "cache")
SEED = 0


def setup(threads: int = 4) -> None:
    """Fixed seeds and a 4-thread cap (other jobs share this machine)."""
    import random
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)


def command(script: str) -> str:
    return f"PYTHONPATH=. venv/bin/python evals/{script}"


def classification_report(gold, pred, labels) -> dict:
    """Accuracy, macro/weighted F1, per-class precision/recall/support and the
    confusion matrix (rows = gold, columns = predicted, in ``labels`` order)."""
    gold, pred = list(gold), list(pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, pred, labels=labels, zero_division=0)
    return {
        "n": len(gold),
        "labels": list(labels),
        "accuracy": round(float(accuracy_score(gold, pred)), 4),
        "macro_f1": round(float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(gold, pred, labels=labels, average="weighted", zero_division=0)), 4),
        "per_class": {
            label: {"precision": round(float(p), 4), "recall": round(float(r), 4),
                    "f1": round(float(f), 4), "support": int(s)}
            for label, p, r, f, s in zip(labels, precision, recall, f1, support)
        },
        "confusion_matrix": confusion_matrix(gold, pred, labels=labels).tolist(),
    }


def argmax_labels(probs: np.ndarray, allowed=None) -> list:
    """Top unified label per row, optionally restricted to ``allowed`` classes."""
    probs = np.asarray(probs, dtype=np.float64)
    if allowed is not None:
        mask = np.array([e in allowed for e in UNIFIED_EMOTIONS])
        probs = np.where(mask, probs, -np.inf)
    return [UNIFIED_EMOTIONS[i] for i in probs.argmax(axis=1)]


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_results(name: str, payload: dict) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")
    return path


def write_cache(name: str, *, ids, gold, probs, available, supported, **extra) -> str:
    """Per-sample cache: ids, gold unified labels, (N, 8) probabilities in
    UNIFIED_EMOTIONS order, availability flags and the model's supported classes."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{name}.npz")
    probs = np.asarray(probs, dtype=np.float32)
    assert probs.ndim == 2 and probs.shape[1] == len(UNIFIED_EMOTIONS), probs.shape
    np.savez_compressed(
        path,
        ids=np.asarray(ids, dtype=str),
        gold=np.asarray(gold, dtype=str),
        probs=probs,
        available=np.asarray(available, dtype=bool),
        supported=np.asarray(supported, dtype=str),
        emotions=np.asarray(UNIFIED_EMOTIONS, dtype=str),
        **{key: np.asarray(value) for key, value in extra.items()},
    )
    return path


def progress(done: int, total: int, label: str = "", step: int = 1) -> None:
    """Print about 20 progress lines per run; ``step`` = items added since the last call."""
    every = max(1, total // 20)
    if done == total or (done - step) // every != done // every:
        print(f"  {label} {done}/{total}", file=sys.stderr, flush=True)
