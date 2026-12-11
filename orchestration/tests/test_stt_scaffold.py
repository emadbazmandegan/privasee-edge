from __future__ import annotations

import subprocess
import sys
import wave
from pathlib import Path

from stt.factory import create_stt_engine, supported_backends
from stt.types import STTEngineConfig


def _write_silent_wav(path: Path, *, sample_rate: int = 16_000, seconds: float = 0.1) -> None:
    n_samples = int(sample_rate * seconds)
    silence = b"\x00\x00" * n_samples
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(silence)


def test_supported_backends_have_mock_and_parakeet():
    backends = supported_backends()
    assert "mock" in backends
    assert "parakeet_onnx_asr" in backends


def test_mock_backend_uses_audio_filename_as_transcript(tmp_path: Path):
    wav_path = tmp_path / "describe_the_scene.wav"
    _write_silent_wav(wav_path)

    engine = create_stt_engine(STTEngineConfig(backend="mock"))
    result = engine.transcribe_file(wav_path)
    assert result.text == "describe the scene"
    assert result.backend == "mock"


def test_main_can_run_stt_mock_dispatch_flow(tmp_path: Path):
    root = Path(__file__).resolve().parent.parent
    wav_path = tmp_path / "find_the_door.wav"
    _write_silent_wav(wav_path)

    cmd = [
        sys.executable,
        str(root / "pipeline" / "main.py"),
        "--mode",
        "simulate",
        "--tts-backend",
        "stdout",
        "--smart-only",
        "--stt-backend",
        "mock",
        "--stt-audio",
        str(wav_path),
        "--stt-dispatch",
        "--stt-only",
    ]
    result = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "[stt:mock]" in result.stdout
    assert "[response]" in result.stdout


def test_main_can_capture_mic_and_run_stt_mock(tmp_path: Path):
    root = Path(__file__).resolve().parent.parent
    source_wav = tmp_path / "source.wav"
    mic_wav = tmp_path / "mic_sample.wav"
    _write_silent_wav(source_wav)

    fake_arecord = tmp_path / "fake_arecord.sh"
    fake_arecord.write_text(
        f'#!/usr/bin/env bash\nset -euo pipefail\nout="${{@: -1}}"\ncp {source_wav} "$out"\n',
        encoding="utf-8",
    )
    fake_arecord.chmod(0o755)

    cmd = [
        sys.executable,
        str(root / "pipeline" / "main.py"),
        "--mode",
        "simulate",
        "--tts-backend",
        "stdout",
        "--smart-only",
        "--stt-backend",
        "mock",
        "--stt-mic",
        "--stt-mic-duration",
        "1",
        "--stt-mic-arecord-bin",
        str(fake_arecord),
        "--stt-mic-output",
        str(mic_wav),
        "--stt-only",
    ]
    result = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "[stt] captured mic audio:" in result.stdout
    assert "[stt:mock]" in result.stdout
