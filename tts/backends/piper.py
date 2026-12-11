from __future__ import annotations

import subprocess
from pathlib import Path
from shutil import which
from time import time_ns

from tts.backends.base import TTSEngine
from tts.types import TTSEngineConfig

_VOICE_PRESETS = {
    "amy-low": Path.home() / ".local/share/piper/voices/en_US-amy-low.onnx",
    "en_US-amy-low": Path.home() / ".local/share/piper/voices/en_US-amy-low.onnx",
}


def _resolve_default_piper_binary() -> Path | None:
    preferred = Path.home() / "piper-tts/piper/piper"
    if preferred.exists():
        return preferred
    binary = which("piper")
    return Path(binary) if binary else None


class PiperTTSEngine(TTSEngine):
    backend_name = "piper"

    def __init__(self, config: TTSEngineConfig) -> None:
        super().__init__(config)

        piper_binary = config.piper_binary or _resolve_default_piper_binary()
        if piper_binary is None or not Path(piper_binary).exists():
            raise FileNotFoundError("Piper binary not found. Set --tts-piper-bin explicitly.")
        self._piper_binary = Path(piper_binary).expanduser().resolve()

        model_path = config.model_path
        if model_path is None:
            model_path = _VOICE_PRESETS.get(config.voice)
        if model_path is None:
            available = ", ".join(sorted(_VOICE_PRESETS))
            raise ValueError(f"Unknown voice '{config.voice}'. Available presets: {available}")
        self._model_path = Path(model_path).expanduser().resolve()
        if not self._model_path.exists():
            raise FileNotFoundError(f"Piper voice model not found: {self._model_path}")

        config_path = config.config_path or Path(f"{self._model_path}.json")
        self._config_path = Path(config_path).expanduser().resolve()
        if not self._config_path.exists():
            raise FileNotFoundError(f"Piper voice config not found: {self._config_path}")

        playback_binary = config.playback_binary
        if playback_binary is None:
            aplay = which("aplay")
            playback_binary = Path(aplay) if aplay else None
        self._playback_binary = Path(playback_binary).expanduser().resolve() if playback_binary else None
        self._playback_device = config.playback_device.strip() if config.playback_device else None

        output_dir = config.output_dir or Path("/tmp/privasee_tts")
        self._output_dir = Path(output_dir).expanduser().resolve()
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def _synthesize(self, text: str, *, playback: bool) -> None:
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            return

        if bool(self.config.extra.get("dry_run")):
            return

        wav_path = self._output_dir / f"piper_{time_ns()}.wav"
        cmd = [
            str(self._piper_binary),
            "--model",
            str(self._model_path),
            "--config",
            str(self._config_path),
            "--output_file",
            str(wav_path),
            "--quiet",
        ]
        try:
            proc = subprocess.run(
                cmd,
                input=(cleaned + "\n").encode("utf-8"),
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            if proc.returncode != 0:
                return

            if playback and self._playback_binary is not None:
                playback_cmd = [str(self._playback_binary), "-q"]
                if self._playback_device:
                    playback_cmd.extend(["-D", self._playback_device])
                playback_cmd.append(str(wav_path))
                subprocess.run(
                    playback_cmd,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                )
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass

    def speak(self, text: str) -> None:
        self._synthesize(text, playback=True)

    def warmup(self) -> None:
        # Pre-warm Piper model/session without audible output.
        self._synthesize("warmup", playback=False)
