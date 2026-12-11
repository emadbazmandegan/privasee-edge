from __future__ import annotations

import re
import tempfile
import wave
from datetime import UTC, datetime
from pathlib import Path

from apps.runtime.config import AudioInputConfig, ensure_python_paths
from apps.runtime.runtime_types import QuestionAudioResult

ensure_python_paths()
from audio.mic_input import MicCaptureConfig, capture_wav_from_mic, list_audio_devices  # noqa: E402


def _first_capture_device(arecord_binary: Path) -> str | None:
    capture_text = list_audio_devices(capture_binary=arecord_binary).get("capture", "")
    for line in capture_text.splitlines():
        match = re.search(r"card\s+(\d+):.*device\s+(\d+):", line)
        if match:
            return f"plughw:{match.group(1)},{match.group(2)}"
    return None


def make_silent_clip(path: Path) -> None:
    """One tenth of a second of silence for warmup and mock transcription."""
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(bytes(3200))


class DemoQuestion:
    """Exercise the file-based STT contract without opening a microphone."""

    def __init__(self) -> None:
        self._directory = tempfile.TemporaryDirectory(prefix="privasee-demo-")
        self._path = Path(self._directory.name) / "describe_the_scene.wav"
        make_silent_clip(self._path)

    def capture(self) -> QuestionAudioResult:
        return QuestionAudioResult(wav_path=self._path, duration_s=0.1)

    def close(self) -> None:
        self._directory.cleanup()


class QuestionAudioRecorder:
    def __init__(self, config: AudioInputConfig) -> None:
        self._config = config
        # Keep only the latest question unless the caller requests a recording directory.
        self._temporary = None
        if config.mic_output_dir is None:
            self._temporary = tempfile.TemporaryDirectory(prefix="privasee-mic-")
            self._root = Path(self._temporary.name)
        else:
            self._root = config.mic_output_dir.expanduser().resolve()

    def close(self) -> None:
        if self._temporary is not None:
            self._temporary.cleanup()

    def capture(self) -> QuestionAudioResult:
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        output_path = self._root / ("question.wav" if self._temporary else f"question_{ts}.wav")
        base_kwargs = dict(
            output_path=output_path,
            duration_s=float(self._config.mic_duration_s),
            sample_rate_hz=int(self._config.mic_rate_hz),
            channels=int(self._config.mic_channels),
            sample_format=str(self._config.mic_format),
            arecord_binary=self._config.mic_arecord_bin,
        )
        try:
            captured = capture_wav_from_mic(
                MicCaptureConfig(
                    **base_kwargs,
                    capture_device=self._config.mic_device,
                )
            )
        except Exception:
            if self._config.mic_device is not None:
                raise
            fallback_device = _first_capture_device(self._config.mic_arecord_bin)
            if fallback_device is None:
                raise
            captured = capture_wav_from_mic(
                MicCaptureConfig(
                    **base_kwargs,
                    capture_device=fallback_device,
                )
            )
        return QuestionAudioResult(
            wav_path=captured,
            duration_s=float(self._config.mic_duration_s),
        )
