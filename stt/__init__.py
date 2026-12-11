"""Modular STT scaffold for Privasee."""

from stt.factory import create_stt_engine, supported_backends
from stt.types import STTEngineConfig, STTResult

__all__ = [
    "STTEngineConfig",
    "STTResult",
    "create_stt_engine",
    "supported_backends",
]
