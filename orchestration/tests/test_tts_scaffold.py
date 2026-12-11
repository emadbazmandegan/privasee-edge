from __future__ import annotations

import time
from pathlib import Path

from audio.tts_output import TTSOutput

from tts.factory import create_tts_engine, supported_backends
from tts.types import TTSEngineConfig


def test_tts_backends_include_stdout_and_piper():
    backends = supported_backends()
    assert "stdout" in backends
    assert "piper" in backends


def test_stdout_tts_engine_prints_text(capsys):
    engine = create_tts_engine(TTSEngineConfig(backend="stdout"))
    engine.speak("hello tts")
    out = capsys.readouterr().out
    assert "[TTS] hello tts" in out


def test_tts_output_queue_with_stdout_backend(capsys):
    tts = TTSOutput(backend="stdout")
    tts.speak("queued speech")
    time.sleep(0.2)
    tts.close()
    out = capsys.readouterr().out
    assert "[TTS] queued speech" in out


def test_piper_engine_passes_speaker_device_to_aplay(monkeypatch, tmp_path: Path):
    piper_bin = tmp_path / "piper"
    piper_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    piper_bin.chmod(0o755)

    model_path = tmp_path / "voice.onnx"
    model_path.write_bytes(b"model")
    config_path = tmp_path / "voice.onnx.json"
    config_path.write_text("{}", encoding="utf-8")

    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        args = [str(x) for x in cmd]
        calls.append(args)
        if "--output_file" in args:
            wav_path = Path(args[args.index("--output_file") + 1])
            wav_path.write_bytes(b"RIFF....WAVE")

        class _Proc:
            returncode = 0

        return _Proc()

    monkeypatch.setattr("tts.backends.piper.subprocess.run", _fake_run)

    engine = create_tts_engine(
        TTSEngineConfig(
            backend="piper",
            model_path=model_path,
            config_path=config_path,
            piper_binary=piper_bin,
            playback_binary=Path("/usr/bin/aplay"),
            playback_device="plughw:0,0",
            output_dir=tmp_path,
        )
    )
    engine.speak("hello")

    playback_call = calls[-1]
    assert playback_call[0] == "/usr/bin/aplay"
    assert "-D" in playback_call
    assert "plughw:0,0" in playback_call
