from __future__ import annotations

from pathlib import Path

from apps.runtime.audio_question import QuestionAudioRecorder, _first_capture_device
from apps.runtime.config import AudioInputConfig


def test_first_capture_device_parses_arecord_output(monkeypatch):
    def _fake_list_audio_devices(**kwargs):
        _ = kwargs
        return {
            "capture": (
                "**** List of CAPTURE Hardware Devices ****\n"
                "card 2: ArrayUAC10 [ReSpeaker], device 0: USB Audio [USB Audio]\n"
            )
        }

    monkeypatch.setattr("apps.runtime.audio_question.list_audio_devices", _fake_list_audio_devices)
    dev = _first_capture_device(Path("/usr/bin/arecord"))
    assert dev == "plughw:2,0"


def test_question_audio_recorder_retries_with_detected_device(monkeypatch, tmp_path: Path):
    cfg = AudioInputConfig()
    cfg.mic_output_dir = tmp_path
    cfg.mic_device = None

    calls: list[object] = []

    def _fake_capture(config):
        calls.append(config.capture_device)
        if config.capture_device is None:
            raise RuntimeError("default failed")
        out = Path(config.output_path)
        out.write_bytes(b"RIFF....WAVE")
        return out

    monkeypatch.setattr("apps.runtime.audio_question.capture_wav_from_mic", _fake_capture)
    monkeypatch.setattr("apps.runtime.audio_question._first_capture_device", lambda _bin: "plughw:2,0")

    recorder = QuestionAudioRecorder(cfg)
    res = recorder.capture()
    assert res.wav_path.exists()
    assert calls == [None, "plughw:2,0"]
