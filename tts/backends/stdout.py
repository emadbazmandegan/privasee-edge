from __future__ import annotations

from tts.backends.base import TTSEngine


class StdoutTTSEngine(TTSEngine):
    backend_name = "stdout"

    def speak(self, text: str) -> None:
        print(f"[TTS] {text}", flush=True)

    def warmup(self) -> None:
        return None
