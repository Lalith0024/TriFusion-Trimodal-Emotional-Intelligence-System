"""
evals/vision_fer2013.py
───────────────────────
The project's fine-tuned EfficientNet-B0 (models/vision/efficientnet_fer2013.pth)
on the FER2013 public test split (data/raw/fer2013/test/<class>/*.jpg, n=7178).

Preprocessing lives in fer_preprocess() below and matches training
(src/vision/emotion_model.get_transforms(train=False) via ImageFolder): the
48x48 grayscale face is replicated to 3 channels, resized to 224x224
(bilinear), scaled to [0, 1] and ImageNet-normalised. CPU, 4 threads.

Metrics are in FER2013's own 7 classes (no "calm"). The per-sample cache stores
8-key unified vectors (calm = 0) for the fusion evaluation.

Usage (repo root):  PYTHONPATH=. venv/bin/python evals/vision_fer2013.py
Writes evals/results/vision_fer2013.json and evals/cache/vision_fer2013.npz.
"""

from evals.common import (REPO_ROOT, argmax_labels, classification_report, command, progress, setup,
                          sha256, write_cache, write_results)

import os
import time

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from config.emotions import FER2013_LABELS, UNIFIED_EMOTIONS
from src.vision.emotion_model import FacialEmotionNet

NAME = "vision_fer2013"
CHECKPOINT = os.path.join(REPO_ROOT, "models/vision/efficientnet_fer2013.pth")
TEST_ROOT = os.path.join(REPO_ROOT, "data/raw/fer2013/test")
# Folder names on disk -> FER2013_LABELS (ImageFolder's alphabetical order at training time).
FOLDER_TO_LABEL = {"angry": "angry", "disgust": "disgusted", "fear": "fearful", "happy": "happy",
                   "neutral": "neutral", "sad": "sad", "surprise": "surprised"}
BATCH = 64

_TO_TENSOR = T.Compose([
    T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def fer_preprocess(image: Image.Image) -> torch.Tensor:
    """Face crop (any PIL mode) -> (3, 224, 224) tensor exactly as the model was trained:
    grayscale replicated to 3 channels, 224x224 bilinear, ImageNet normalisation.

    The live path (src/vision/inference.py) feeds an RGB colour crop instead;
    it should call this function so live and evaluation share one preprocessing.
    """
    return _TO_TENSOR(image.convert("L").convert("RGB"))


def list_test_images():
    folders = sorted(os.listdir(TEST_ROOT))
    assert sorted(FOLDER_TO_LABEL) == folders, f"unexpected FER2013 folders: {folders}"
    items = []
    for folder in folders:
        for name in sorted(os.listdir(os.path.join(TEST_ROOT, folder))):
            if name.lower().endswith((".jpg", ".png")):
                items.append((f"{folder}/{name}", FOLDER_TO_LABEL[folder]))
    return items


def main():
    setup()
    assert FER2013_LABELS == [FOLDER_TO_LABEL[f] for f in sorted(FOLDER_TO_LABEL)]
    model = FacialEmotionNet(pretrained=False)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    model.eval()

    items = list_test_images()
    print(f"[vision] {len(items)} FER2013 test images, CPU x{torch.get_num_threads()}", flush=True)
    probs7 = np.zeros((len(items), len(FER2013_LABELS)), dtype=np.float32)
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(items), BATCH):
            chunk = items[start:start + BATCH]
            batch = torch.stack([fer_preprocess(Image.open(os.path.join(TEST_ROOT, rel))) for rel, _ in chunk])
            probs7[start:start + len(chunk)] = torch.softmax(model(batch), dim=-1).numpy()
            progress(start + len(chunk), len(items), "vision", step=len(chunk))
    elapsed = time.perf_counter() - started

    ids = [rel for rel, _ in items]
    gold = [label for _, label in items]
    pred = [FER2013_LABELS[i] for i in probs7.argmax(axis=1)]
    report = classification_report(gold, pred, FER2013_LABELS)

    probs8 = np.zeros((len(items), len(UNIFIED_EMOTIONS)), dtype=np.float32)
    for i, label in enumerate(FER2013_LABELS):
        probs8[:, UNIFIED_EMOTIONS.index(label)] = probs7[:, i]
    assert argmax_labels(probs8) == pred
    supported = [e for e in UNIFIED_EMOTIONS if e in FER2013_LABELS]

    write_cache(NAME, ids=ids, gold=gold, probs=probs8, available=np.ones(len(items), bool),
                supported=supported)
    path = write_results(NAME, {
        "evaluation": "Vision: fine-tuned EfficientNet-B0 on FER2013 public test split",
        "command": command("vision_fer2013.py"),
        "protocol": {
            "dataset": "FER2013 test split as on disk (data/raw/fer2013/test, 7 class folders)",
            "checkpoint": "models/vision/efficientnet_fer2013.pth (fine-tuned in this project)",
            "checkpoint_sha256": sha256(CHECKPOINT),
            "preprocessing": "evals/vision_fer2013.py fer_preprocess: grayscale replicated to 3 channels, "
                             "Resize 224x224 bilinear, ToTensor, ImageNet mean/std",
            "prediction": "argmax of softmax over the 7 FER2013 classes",
            "device": f"cpu, {torch.get_num_threads()} threads",
            "seed": 0,
        },
        "n": len(items),
        "metrics": report,
        "mean_probability_by_gold": {
            label: {p: round(float(v), 4) for p, v in zip(FER2013_LABELS, probs7[np.array(gold) == label].mean(0))}
            for label in FER2013_LABELS
        },
        "runtime_s": round(elapsed, 1),
        "cache": f"evals/cache/{NAME}.npz",
    })
    print(f"[vision] n={len(items)} accuracy={report['accuracy']} macro_f1={report['macro_f1']} "
          f"weighted_f1={report['weighted_f1']} ({elapsed:.0f}s) -> {path}", flush=True)


if __name__ == "__main__":
    main()
