"""
TTS output queue with pluggable backend.

Preferred backend uses Piper (amy-low). To force a specific command, set:
  VISION_TTS_COMMAND="path/to/command --flag"
The spoken text is appended as the final CLI argument.
"""

from __future__ import annotations

import os
import queue
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from tts.factory import create_tts_engine
from tts.types import TTSEngineConfig


@dataclass(order=True)
class _QueueItem:
    priority: int
    order: int
    text: str = field(compare=False)


class TTSOutput:
    def __init__(
        self,
        command: list[str] | None = None,
        *,
        backend: str | None = None,
        voice: str | None = None,
        model_path: Path | None = None,
        piper_binary: Path | None = None,
        playback_binary: Path | None = None,
        playback_device: str | None = None,
    ) -> None:
        if command is None:
            raw = os.environ.get("VISION_TTS_COMMAND", "").strip()
            command = shlex.split(raw) if raw else None
        self._command = command
        self._engine = None
        if not self._command:
            resolved_backend = (
                backend or os.environ.get("PRIVASEE_TTS_BACKEND", "piper").strip() or "piper"
            )
            resolved_voice = (
                voice or os.environ.get("PRIVASEE_TTS_VOICE", "amy-low").strip() or "amy-low"
            )
            try:
                self._engine = create_tts_engine(
                    TTSEngineConfig(
                        backend=resolved_backend,
                        voice=resolved_voice,
                        model_path=model_path,
                        piper_binary=piper_binary,
                        playback_binary=playback_binary,
                        playback_device=playback_device,
                    )
                )
            except Exception as exc:
                print(
                    f"[TTS][warn] failed to init backend '{resolved_backend}': {exc}; falling back to stdout"
                )
                self._engine = create_tts_engine(TTSEngineConfig(backend="stdout", voice=resolved_voice))
        self._queue: "queue.PriorityQueue[_QueueItem]" = queue.PriorityQueue()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._run, name="tts-output", daemon=True)
        self._counter = 0
        self._muted = False
        self._worker.start()

    def mute(self) -> None:
        self._muted = True

    def resume(self) -> None:
        self._muted = False

    def speak(self, text: str, priority: int = 1) -> None:
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            return
        if self._muted and priority > 0:
            return
        self._counter += 1
        self._queue.put(_QueueItem(priority=priority, order=self._counter, text=cleaned))

    def close(self) -> None:
        self.drain(timeout_s=2.0)
        self._stop_event.set()
        self._worker.join(timeout=2.0)
        if self._engine is not None:
            self._engine.close()

    def drain(self, timeout_s: float = 2.0) -> None:
        if getattr(self._queue, "unfinished_tasks", 0) == 0:
            return
        if timeout_s <= 0:
            self._queue.join()
            return
        # Wait for all queued/active utterances (not just queue-empty) to avoid cutting off active playback.
        cutoff = time.monotonic() + max(0.0, timeout_s)
        while time.monotonic() < cutoff:
            if getattr(self._queue, "unfinished_tasks", 0) == 0:
                return
            time.sleep(0.02)

    def warmup(self) -> None:
        if self._engine is None:
            return
        warmup = getattr(self._engine, "warmup", None)
        if callable(warmup):
            warmup()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._emit(item.text)
            finally:
                self._queue.task_done()

    def _emit(self, text: str) -> None:
        if self._command:
            subprocess.run(
                [*self._command, text],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        if self._engine is not None:
            try:
                self._engine.speak(text)
                return
            except Exception as exc:
                print(f"[TTS][warn] backend speak failed: {exc}")
        print(f"[TTS] {text}", flush=True)
