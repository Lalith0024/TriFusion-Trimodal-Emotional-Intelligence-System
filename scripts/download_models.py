"""Pre-download the two public checkpoints the audio and text paths use as-is.

    PYTHONPATH=. python scripts/download_models.py

  audio: superb/wav2vec2-base-superb-er   -> AUDIO_MODEL_PATH (models/audio/wav2vec2_ravdess)
  text:  SamLowe/roberta-base-go_emotions -> TEXT_MODEL_PATH  (models/text/roberta_goemotions)

Both are pinned to a hub commit (src/pipeline/model_status.py). A target folder
that already holds a usable checkpoint is left untouched, so the script is
idempotent and a no-op on a machine with local copies. Safe to run in a Docker
build to bake the models into the image. The vision checkpoint is this
project's own and is not downloaded here.
"""

import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline.model_status import PROJECT_ROOT, hub_revision, resolve_local_dir  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("download_models")

DOWNLOADS = [
    ("AUDIO_MODEL_PATH", "models/audio/wav2vec2_ravdess", "superb/wav2vec2-base-superb-er",
     ["config.json", "preprocessor_config.json", "pytorch_model.bin"]),
    ("TEXT_MODEL_PATH", "models/text/roberta_goemotions", "SamLowe/roberta-base-go_emotions",
     ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
      "special_tokens_map.json"]),
]


def main() -> int:
    from huggingface_hub import snapshot_download
    for env_name, default_path, hub_id, files in DOWNLOADS:
        target = os.path.join(PROJECT_ROOT, os.getenv(env_name, default_path))  # absolute stays absolute
        if resolve_local_dir(target):
            logger.info("%s: local copy present at %s, skipping", hub_id, target)
            continue
        logger.info("%s: downloading to %s", hub_id, target)
        snapshot_download(repo_id=hub_id, revision=hub_revision(hub_id),
                          allow_patterns=files, local_dir=target)
        if not resolve_local_dir(target):
            logger.error("%s: download finished but %s is incomplete", hub_id, target)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
