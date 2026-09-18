"""
src/vision/inference.py
───────────────────────
Real-time vision inference pipeline.

Flow per frame:
  1. FaceDetector detects + crops face region from BGR frame.
  2. Crop is preprocessed (BGR→RGB PIL → ImageNet normalise → tensor).
  3. FacialEmotionNet produces 7-class FER2013 probabilities.
  4. Probabilities are remapped to the unified 8-class schema
     ("calm" will always be 0 from vision since it's not a FER2013 class).
  5. Returns a dict compatible with FusionInference.fuse().

Graceful degradation:
  If no face is detected, returns uniform 1/8 distribution so downstream
  fusion still receives a valid tensor and the system keeps running.
"""

import os
import torch
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms
from src.vision.emotion_model import FacialEmotionNet
from src.vision.face_detector import FaceDetector
from config.emotions import FER2013_LABELS, UNIFIED_EMOTIONS
from src.pipeline.model_status import ModelStatus
import logging
import time
from src.pipeline.result_contract import unavailable_result

logger = logging.getLogger(__name__)

# Pre-bake the val-time transform for speed (no re-instantiation per call)
_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class VisionInference:
    """
    Thread-safe vision emotion inference.
    Instantiate once and call .predict(frame) repeatedly.
    """

    def __init__(self, model_path: str = None):
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        self.model = FacialEmotionNet(pretrained=True).to(self.device)

        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Vision checkpoint is required for live inference: {model_path}"
            )
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device, weights_only=True)
        )
        logger.info("Vision model loaded from %s", model_path)

        self.model.eval()
        self.face_detector = FaceDetector()
        self.status = ModelStatus(
            modality="vision", requested_source=model_path, loaded_source=model_path,
            mode="trained", label_count=len(FER2013_LABELS), device=str(self.device), ready=True,
        )

    def predict(self, frame: np.ndarray) -> dict:
        """
        Run full vision pipeline on a single BGR frame.

        Args:
            frame: (H, W, 3) uint8 BGR array from cv2.VideoCapture.

        Returns:
            {
              "probabilities":  dict[emotion → float],  # unified 8-class
              "dominant":       str,
              "confidence":     float,
              "face_detected":  bool,
              "bbox":           dict | None
            }
        """
        captured_at = time.time()
        started = time.perf_counter()
        face_crop, bbox_info = self.face_detector.detect_and_crop(frame)

        # No face → return uniform distribution so fusion can still run
        if face_crop is None:
            return unavailable_result(
                "no_face", captured_at=captured_at, face_detected=False, bbox=None,
                input_quality={"status": "no_face", "brightness": None, "blur": None,
                               "face_area_ratio": 0.0},
            )

        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        frame_area = max(1, frame.shape[0] * frame.shape[1])
        face_ratio = float((bbox_info["w"] * bbox_info["h"]) / frame_area)
        quality = min(1.0, face_ratio / 0.15)
        quality *= min(1.0, blur / 100.0)
        if brightness < 45 or brightness > 220:
            quality *= 0.5

        # BGR (cv2) → RGB PIL → ImageNet-normalised tensor
        face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        face_pil = Image.fromarray(face_rgb)
        tensor   = _TRANSFORM(face_pil).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            probs = self.model.get_probabilities(tensor).squeeze().cpu().numpy()

        # Map FER2013 7-class → unified 8-class
        # FER2013 has no "calm" class so it remains 0.0
        unified_probs = {e: 0.0 for e in UNIFIED_EMOTIONS}
        for i, label in enumerate(FER2013_LABELS):
            unified_probs[label] += float(probs[i])

        # Re-normalise in case of floating point drift
        total = sum(unified_probs.values())
        if total > 0:
            unified_probs = {k: v / total for k, v in unified_probs.items()}

        dominant   = max(unified_probs, key=unified_probs.get)
        confidence = unified_probs[dominant]

        return {
            "probabilities": unified_probs,
            "dominant":      dominant,
            "confidence":    confidence,
            "face_detected": True,
            "bbox":          bbox_info,
            "status":        "valid" if quality >= 0.25 else "low_quality",
            "available":     quality >= 0.25,
            "quality":       round(quality, 3),
            "model_reliability": 1.0,
            "reason":        None if quality >= 0.25 else "poor_face_quality",
            "input_quality": {"status": "ready" if quality >= 0.25 else "poor_quality",
                              "brightness": round(brightness, 1), "blur": round(blur, 1),
                              "face_area_ratio": round(face_ratio, 3)},
            "captured_at": captured_at,
            "published_at": time.time(),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }

    def close(self):
        """Release MediaPipe detector resources."""
        self.face_detector.close()
