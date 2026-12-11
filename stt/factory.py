from __future__ import annotations

from stt.backends.mock import MockSTTEngine
from stt.backends.parakeet_onnx_asr import ParakeetOnnxAsrEngine
from stt.types import STTEngineConfig

_BACKENDS = {
    "mock": MockSTTEngine,
    "parakeet_onnx_asr": ParakeetOnnxAsrEngine,
}


def supported_backends() -> tuple[str, ...]:
    return tuple(sorted(_BACKENDS))


def create_stt_engine(config: STTEngineConfig):
    key = str(config.backend).strip().lower()
    backend_cls = _BACKENDS.get(key)
    if backend_cls is None:
        supported = ", ".join(supported_backends())
        raise ValueError(f"Unsupported STT backend '{config.backend}'. Supported: {supported}")
    return backend_cls(config)
