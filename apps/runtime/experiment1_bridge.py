from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKER_LOG_PATH = PROJECT_ROOT / ".local" / "experiment-worker.log"
VALID_POLICIES = ("A", "B", "C", "D")


def _normalize_policy(value: object) -> str:
    policy = str(value or "A").strip().upper()
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unsupported experiment1 policy: {value!r}")
    return policy


class Experiment1WorkerClient:
    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_handle = None

    def _spawn(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if self._stderr_handle is not None:
            try:
                self._stderr_handle.close()
            except Exception:
                pass
        WORKER_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_handle = open(WORKER_LOG_PATH, "a", encoding="utf-8")
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "apps.runtime.experiment1_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_handle,
            text=True,
            bufsize=1,
            cwd=PROJECT_ROOT,
        )
        ready = self._read_message()
        if not ready.get("ok") or ready.get("type") != "ready":
            raise RuntimeError(f"Experiment1 worker failed to start: {ready}")

    def _read_message(self) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise RuntimeError("Experiment1 worker is not running.")
        line = proc.stdout.readline()
        if not line:
            exit_code = proc.poll()
            raise RuntimeError(f"Experiment1 worker exited unexpectedly with code {exit_code}.")
        return json.loads(line)

    def _write_message(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError("Experiment1 worker is not running.")
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()

    def query(
        self,
        *,
        question: str,
        policy: str = "A",
        image_path: str | Path | None = None,
        image_bytes: bytes | None = None,
        frame_rgb: np.ndarray | None = None,
    ) -> dict[str, Any]:
        self._spawn()
        payload: dict[str, Any] = {
            "type": "query",
            "question": " ".join(str(question or "").strip().split()),
            "policy": _normalize_policy(policy),
        }
        if image_path is not None:
            payload["image_path"] = str(Path(image_path).expanduser().resolve())
        elif image_bytes is not None:
            payload["image_b64"] = base64.b64encode(image_bytes).decode("ascii")
        elif frame_rgb is not None:
            bgr = cv2.cvtColor(np.asarray(frame_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(".png", bgr)
            if not ok:
                raise RuntimeError("Failed to encode RGB frame for experiment1 worker.")
            payload["image_b64"] = base64.b64encode(encoded.tobytes()).decode("ascii")
        else:
            raise ValueError("Experiment1 worker query requires image_path, image_bytes, or frame_rgb.")

        self._write_message(payload)
        response = self._read_message()
        if not response.get("ok"):
            raise RuntimeError(str(response.get("error") or "Experiment1 worker request failed."))
        if response.get("type") != "query_result":
            raise RuntimeError(f"Unexpected experiment1 worker response: {response}")
        result = response.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("Experiment1 worker returned invalid result payload.")
        return result

    def close(self) -> None:
        proc = self._proc
        try:
            if proc is not None and proc.poll() is None and proc.stdin is not None:
                self._write_message({"type": "close"})
                try:
                    self._read_message()
                except Exception:
                    pass
        finally:
            if proc is not None:
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            self._proc = None
            if self._stderr_handle is not None:
                try:
                    self._stderr_handle.close()
                except Exception:
                    pass
                self._stderr_handle = None
