from pathlib import Path

from src.pipeline.startup_validator import CheckpointSpec, _validate_path


def test_file_checkpoint_must_be_nonempty(tmp_path: Path):
    checkpoint = tmp_path / "model.pth"
    checkpoint.touch()
    spec = CheckpointSpec("TEST_PATH", str(checkpoint))

    assert _validate_path(checkpoint, spec) == [str(checkpoint)]

    checkpoint.write_bytes(b"weights")
    assert _validate_path(checkpoint, spec) == []


def test_huggingface_checkpoint_requires_config_weights_and_processor(tmp_path: Path):
    spec = CheckpointSpec(
        "TEST_PATH", str(tmp_path), directory=True,
        required_any=(("config.json",), ("model.safetensors", "pytorch_model.bin"),
                      ("preprocessor_config.json", "processor_config.json")),
    )
    (tmp_path / "processor_config.json").write_text("{}")

    missing = _validate_path(tmp_path, spec)
    assert any("config.json" in item for item in missing)
    assert any("model.safetensors" in item for item in missing)

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    assert _validate_path(tmp_path, spec) == []
