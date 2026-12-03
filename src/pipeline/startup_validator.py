import json
import os
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class CheckpointSpec:
    env_name: str
    default_path: str
    directory: bool = False
    required_any: Tuple[Tuple[str, ...], ...] = ()


CHECKPOINT_SPECS: Dict[str, CheckpointSpec] = {
    "vision": CheckpointSpec("VISION_MODEL_PATH", "models/vision/efficientnet_fer2013.pth"),
    "audio": CheckpointSpec(
        "AUDIO_MODEL_PATH", "models/audio/wav2vec2_ravdess", directory=True,
        required_any=(("config.json",), ("model.safetensors", "pytorch_model.bin"),
                      ("preprocessor_config.json", "processor_config.json")),
    ),
    "text": CheckpointSpec(
        "TEXT_MODEL_PATH", "models/text/roberta_goemotions", directory=True,
        required_any=(("config.json",), ("model.safetensors", "pytorch_model.bin"),
                      ("tokenizer.json", "tokenizer_config.json")),
    ),
    "fusion": CheckpointSpec("FUSION_MODEL_PATH", "models/fusion/fusion_mlp.pth"),
}


def _validate_path(path: Path, spec: CheckpointSpec) -> List[str]:
    if not path.exists():
        return [str(path)]
    if not spec.directory:
        return [] if path.is_file() and path.stat().st_size > 0 else [str(path)]
    if not path.is_dir():
        return [str(path)]

    missing = []
    for alternatives in spec.required_any:
        if not any((path / filename).is_file() for filename in alternatives):
            missing.append(f"{path}/({'|'.join(alternatives)})")
    return missing


def _provenance(path: Path, spec: CheckpointSpec, missing: List[str]) -> Optional[str]:
    """"trained", "pretrained" (known public checkpoint, from config.json) or None when missing."""
    if missing:
        return None
    if spec.directory:
        from src.pipeline.model_status import identify_checkpoint
        try:
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            config = {}
        if identify_checkpoint(config):
            return "pretrained"
    return "trained"


def inspect_checkpoints() -> Dict[str, dict]:
    """Inspect the configured checkpoints without loading model libraries.

    ``trained_checkpoint_ready`` is kept for compatibility and means "the files
    are present"; ``provenance`` says whether they are this project's own
    ("trained") or a known public checkpoint used as-is ("pretrained").
    """
    report = {}
    for modality, spec in CHECKPOINT_SPECS.items():
        requested = os.getenv(spec.env_name, spec.default_path)
        missing = _validate_path(Path(requested), spec)
        report[modality] = {
            "requested_source": requested,
            "trained_checkpoint_ready": not missing,
            "checkpoint_ready": not missing,
            "provenance": _provenance(Path(requested), spec, missing),
            "missing": missing,
        }
    return report


def validate_checkpoints() -> Tuple[bool, List[str]]:
    """Validate every intended trained checkpoint, including required files."""
    report = inspect_checkpoints()
    missing = [item for entry in report.values() for item in entry["missing"]]
    for item in missing:
        logger.warning("Missing or incomplete model checkpoint requirement: %s", item)
    return len(missing) == 0, missing
