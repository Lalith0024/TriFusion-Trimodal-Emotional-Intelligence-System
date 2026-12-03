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


def test_inspect_reports_provenance(tmp_path: Path, monkeypatch):
    import json
    from src.pipeline.startup_validator import inspect_checkpoints

    public = tmp_path / "audio"
    public.mkdir()
    (public / "config.json").write_text(json.dumps({
        "architectures": ["Wav2Vec2ForSequenceClassification"],
        "id2label": {"0": "neu", "1": "hap", "2": "ang", "3": "sad"}}))
    (public / "model.safetensors").write_bytes(b"w")
    (public / "preprocessor_config.json").write_text("{}")
    monkeypatch.setenv("AUDIO_MODEL_PATH", str(public))
    monkeypatch.setenv("TEXT_MODEL_PATH", str(tmp_path / "missing"))

    report = inspect_checkpoints()
    assert report["audio"]["provenance"] == "pretrained" and report["audio"]["checkpoint_ready"]
    assert report["audio"]["trained_checkpoint_ready"] is True      # kept for compatibility
    assert report["text"]["provenance"] is None and not report["text"]["checkpoint_ready"]

    (public / "config.json").write_text(json.dumps({"architectures": ["Wav2Vec2ForSequenceClassification"],
                                                    "id2label": {"0": "LABEL_0"}}))
    assert inspect_checkpoints()["audio"]["provenance"] == "trained"
