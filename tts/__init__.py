"""Modular TTS scaffold for Privasee."""

from tts.factory import create_tts_engine, supported_backends
from tts.types import TTSEngineConfig

__all__ = ["TTSEngineConfig", "create_tts_engine", "supported_backends"]
