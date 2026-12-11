from __future__ import annotations

from pathlib import Path

import pytest
from audio.mic_input import MicCaptureConfig, build_arecord_command, capture_wav_from_mic


def test_build_arecord_command_includes_device(tmp_path: Path):
    output = tmp_path / "mic.wav"
    config = MicCaptureConfig(
        output_path=output,
        duration_s=2.2,
        sample_rate_hz=16_000,
        channels=1,
        sample_format="S16_LE",
        capture_device="plughw:1,0",
        arecord_binary=Path("/usr/bin/arecord"),
    )
    cmd = build_arecord_command(config)
    assert cmd[0] == "/usr/bin/arecord"
    assert "-D" in cmd
    assert "plughw:1,0" in cmd
    assert "-d" in cmd
    assert cmd[cmd.index("-d") + 1] == "3"


def test_build_arecord_command_rejects_invalid_duration(tmp_path: Path):
    with pytest.raises(ValueError):
        build_arecord_command(MicCaptureConfig(output_path=tmp_path / "x.wav", duration_s=0.0))


def test_capture_wav_from_mic_checks_output(monkeypatch, tmp_path: Path):
    output = tmp_path / "mic.wav"
    config = MicCaptureConfig(
        output_path=output, duration_s=1.0, arecord_binary=Path("/usr/bin/arecord")
    )

    def _fake_run(cmd, **kwargs):
        output.write_bytes(b"RIFF....WAVE")

        class _Proc:
            returncode = 0
            stderr = ""

        return _Proc()

    monkeypatch.setattr("audio.mic_input.subprocess.run", _fake_run)
    captured = capture_wav_from_mic(config)
    assert captured == output.resolve()
    assert captured.exists()
