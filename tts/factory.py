from __future__ import annotations

from tts.backends.piper import PiperTTSEngine
from tts.backends.stdout import StdoutTTSEngine
from tts.types import TTSEngineConfig

_BACKENDS = {
    "stdout": StdoutTTSEngine,
    "piper": PiperTTSEngine,
}


def supported_backends() -> tuple[str, ...]:
    return tuple(sorted(_BACKENDS))


def create_tts_engine(config: TTSEngineConfig):
    key = str(config.backend).strip().lower()
    backend_cls = _BACKENDS.get(key)
    if backend_cls is None:
        supported = ", ".join(supported_backends())
        raise ValueError(f"Unsupported TTS backend '{config.backend}'. Supported: {supported}")
    return backend_cls(config)
