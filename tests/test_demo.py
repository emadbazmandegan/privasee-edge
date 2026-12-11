from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.runtime import audio_question
from apps.runtime.audio_question import QuestionAudioRecorder
from apps.runtime.config import AudioInputConfig
from apps.runtime.main import build_config, build_parser
from apps.runtime.web_app import create_ui_app


@pytest.fixture
def client(monkeypatch):
    def unexpected_mic(*args, **kwargs):
        pytest.fail("The CPU demo must never record audio")

    monkeypatch.setattr(audio_question, "capture_wav_from_mic", unexpected_mic)
    config = build_config(build_parser().parse_args(["ui", "--image-source", "demo"]))
    with TestClient(create_ui_app(config)) as browser:
        yield browser


def test_browser_demo_full_cycle_and_cleanup(client):
    options = client.get("/api/demo-images").json()
    assert options["runtime_mode"] == "simulate" and options["mock_speech"]
    assert "harbour.png" in options["images"]
    preview = client.get("/api/demo-image-file", params={"name": "harbour.png"})
    assert preview.headers["content-type"] == "image/png"
    result = client.post("/api/cycle", data={"source_mode": "demo", "demo_image": "harbour.png"}).json()
    assert result["success"]
    assert result["stt_text"] == "describe the scene"
    assert "960x540" in result["vlm_answer"]
    assert result["metadata"]["vlm_backend"] == "smart_path_simulate"
    assert result["latency_ms"]["total_ms"] >= result["latency_ms"]["vlm_ms"]
    assert "audio_path" not in result and "image_path" not in result
    assert client.get("/api/last-image").content == preview.content
    assert client.app.state.experiment1_runner is None


def test_manual_upload_and_failed_decode_clear_previous_preview(client):
    sample = client.get("/api/demo-image-file", params={"name": "harbour.png"}).content
    for content, expected in [(sample, True), (b"invalid image", False)]:
        result = client.post(
            "/api/cycle",
            data={"source_mode": "manual"},
            files={"image": ("img.png", content, "image/png")},
        )
        assert result.json()["success"] is expected
        assert client.get("/api/last-image").status_code == (200 if expected else 404)


def test_unavailable_hardware_and_unknown_sources_rejected(client):
    for fields in [
        {"source_mode": "smart-camera"},
        {"source_mode": "other"},
        {"backend_mode": "experiment1"},
    ]:
        assert client.post("/api/cycle", data=fields).status_code == 400
    assert client.get("/api/demo-image-file", params={"name": "missing.png"}).status_code == 404


def test_default_microphone_uses_one_ephemeral_file(monkeypatch):
    def capture(config):
        config.output_path.write_bytes(b"fixture")
        return config.output_path

    monkeypatch.setattr(audio_question, "capture_wav_from_mic", capture)
    recorder = QuestionAudioRecorder(AudioInputConfig())
    try:
        path = recorder.capture().wav_path
        assert path.exists()
        assert recorder.capture().wav_path == path
    finally:
        recorder.close()
    assert not path.exists() and not path.parent.exists()


def test_explicit_recording_directory_is_retained(monkeypatch, tmp_path: Path):
    def capture(config):
        config.output_path.write_bytes(b"fixture")
        return config.output_path

    monkeypatch.setattr(audio_question, "capture_wav_from_mic", capture)
    recorder = QuestionAudioRecorder(AudioInputConfig(mic_output_dir=tmp_path))
    path = recorder.capture().wav_path
    recorder.close()
    assert path.parent == tmp_path and path.exists()
