"""Runtime model identity and readiness contracts.

Path existence is not model readiness. ``ModelStatus`` records what was
requested and what was actually loaded so every consumer can be truthful.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Literal, Optional


# trained:    a checkpoint produced by this project (not a known public one)
# pretrained: a third-party public checkpoint used as-is
# fallback:   a stand-in loaded because the requested model could not be loaded
ModelMode = Literal["trained", "pretrained", "fallback", "deterministic", "simulation", "unavailable"]

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Public checkpoints recognised from config.json alone (architecture + label
# names), so identity costs no weight hashing at startup. A fine-tune that kept
# the same head and labels is reported as the public model: the safe direction.
# "revision" pins the hub commit that downloads use (scripts/download_models.py).
KNOWN_PUBLIC_CHECKPOINTS = {
    "superb/wav2vec2-base-superb-er": {
        "revision": "441a7599c3b22107314dcbd9166621c5c83f2cc5",
        "architectures": ["Wav2Vec2ForSequenceClassification"],
        "labels": ["ang", "hap", "neu", "sad"],
    },
    "SamLowe/roberta-base-go_emotions": {
        "revision": "d75048347613a25d77de8cf6412eaae9fa7b26be",
        "architectures": ["RobertaForSequenceClassification"],
        "labels": sorted([
            "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
            "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
            "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
            "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
        ]),
    },
}


@dataclass(frozen=True)
class ModelStatus:
    modality: str
    requested_source: str
    loaded_source: Optional[str]
    mode: ModelMode
    label_count: int
    device: str
    ready: bool
    warning: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


def identify_checkpoint(config: dict) -> Optional[str]:
    """Hub id of the known public checkpoint this config.json describes, else None."""
    if not isinstance(config, dict):
        return None
    labels = sorted(str(v).strip().lower() for v in (config.get("id2label") or {}).values())
    architectures = list(config.get("architectures") or [])
    for hub_id, signature in KNOWN_PUBLIC_CHECKPOINTS.items():
        if architectures == signature["architectures"] and labels == signature["labels"]:
            return hub_id
    return None


def resolve_local_dir(model_path: Optional[str], weight_files=("model.safetensors", "pytorch_model.bin")) -> Optional[str]:
    """Absolute path of a usable local Hugging Face folder (config + weights), else None."""
    if not model_path:
        return None
    path = model_path if os.path.isabs(model_path) else os.path.join(PROJECT_ROOT, model_path)
    if os.path.isfile(os.path.join(path, "config.json")) and any(
            os.path.isfile(os.path.join(path, name)) for name in weight_files):
        return path
    return None


def describe_checkpoint(config: dict, loaded_from: str, is_local: bool) -> tuple:
    """(mode, loaded_source) that truthfully names what was loaded."""
    hub_id = identify_checkpoint(config)
    if hub_id:
        return "pretrained", f"{hub_id} ({'local copy' if is_local else 'hub'})"
    return "trained", loaded_from


@lru_cache(maxsize=1)
def _model_config() -> dict:
    try:
        import yaml
        with open(os.path.join(PROJECT_ROOT, "config", "config.yaml"), encoding="utf-8") as handle:
            return (yaml.safe_load(handle) or {}).get("models") or {}
    except Exception:
        return {}


def configured_reliability(modality: str, default: float) -> float:
    """models.<modality>.reliability from config.yaml (clamped to [0, 1]), else ``default``."""
    value = (_model_config().get(modality) or {}).get("reliability")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return min(1.0, max(0.0, value)) if value == value else default


def hub_revision(hub_id: str) -> Optional[str]:
    """Pinned commit for a known public checkpoint (None for anything else)."""
    return (KNOWN_PUBLIC_CHECKPOINTS.get(hub_id) or {}).get("revision")


def resolve_device():
    """Inference device: CPU unless TRIFUSION_DEVICE explicitly asks otherwise.

    CPU is the safe default (MPS initialisation is flaky inside worker threads
    and free hosting tiers have no GPU). TRIFUSION_DEVICE may be ``cuda``,
    ``mps`` or ``auto``; an unavailable request falls back to CPU.
    """
    import os
    import torch

    requested = os.getenv("TRIFUSION_DEVICE", "cpu").strip().lower()
    if requested in ("cuda", "auto") and torch.cuda.is_available():
        return torch.device("cuda")
    if requested in ("mps", "auto") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
