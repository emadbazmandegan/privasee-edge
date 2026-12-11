from __future__ import annotations

import base64
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np

HEF_DIR = Path(__file__).resolve().parents[2] / "vision" / "models" / "hef"
SYSTEM_DIST_PACKAGES = Path("/usr/lib/python3/dist-packages")
VALID_POLICIES = {"A", "B", "C", "D"}
VLM_HEF_CANDIDATES = (
    HEF_DIR / "Qwen2-VL-2B-Instruct.hef",
    HEF_DIR / "qwen2_vl_2b_instruct.hef",
)

if str(SYSTEM_DIST_PACKAGES) not in sys.path and SYSTEM_DIST_PACKAGES.exists():
    sys.path.append(str(SYSTEM_DIST_PACKAGES))

from benchmarks.vizwiz.pipeline.direct_qa_backend import DirectQABackend, DirectQABackendConfig  # noqa: E402


def _resolve_vlm_hef() -> Path:
    for candidate in VLM_HEF_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find experiment_1 VLM HEF under {HEF_DIR}")


def _normalize_policy(value: object) -> str:
    policy = str(value or "A").strip().upper()
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unsupported policy: {value!r}")
    return policy


def _load_frame_rgb(payload: dict[str, Any]):
    image_path = str(payload.get("image_path") or "").strip()
    if image_path:
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {image_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), str(Path(image_path).expanduser().resolve())

    image_b64 = str(payload.get("image_b64") or "").strip()
    if not image_b64:
        raise ValueError("Worker request requires either image_path or image_b64.")
    image_bytes = base64.b64decode(image_b64.encode("ascii"))
    arr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise RuntimeError("Failed to decode image_b64 payload.")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB), None


class WorkerBackend:
    def __init__(self, *, prompt_version: int = 2) -> None:
        self._prompt_version = int(prompt_version)
        self._vlm_hef_path = _resolve_vlm_hef()
        self._backend_by_policy: dict[str, DirectQABackend] = {}

    def _build_backend(self, policy: str) -> DirectQABackend:
        return DirectQABackend(
            config=DirectQABackendConfig(
                simulate=False,
                hef_dir=HEF_DIR,
                vlm_hef_path=self._vlm_hef_path,
                qa_profile="latency",
                qa_policy=policy,
                enable_yolo=policy == "B",
                enable_ocr=policy == "C",
                prompt_version=self._prompt_version,
            )
        )

    def _get_backend(self, policy: str) -> DirectQABackend:
        backend = self._backend_by_policy.get(policy)
        if backend is None:
            backend = self._build_backend(policy)
            self._backend_by_policy[policy] = backend
        return backend

    def query(self, payload: dict[str, Any]) -> dict[str, Any]:
        policy = _normalize_policy(payload.get("policy"))
        question = " ".join(str(payload.get("question") or "").strip().split())
        if not question:
            raise ValueError("Question is required.")

        frame_rgb, resolved_path = _load_frame_rgb(payload)
        backend = self._get_backend(policy)
        qa = backend.answer_visual_question(question, frame_rgb=frame_rgb)
        if not qa.attempts:
            raise RuntimeError(qa.answer)

        return {
            "image_path": resolved_path,
            "question": question,
            "policy": policy,
            "answering_mode": str(qa.route),
            "answer": str(qa.answer).strip(),
            "vlm_latency_ms": round(
                float(getattr(qa, "vlm_latency_ms", 0.0) or getattr(qa, "latency_ms", 0.0)), 3
            ),
            "yolo_latency_ms": round(float(getattr(qa, "yolo_latency_ms", 0.0) or 0.0), 3),
            "ocr_latency_ms": round(float(getattr(qa, "ocr_latency_ms", 0.0) or 0.0), 3),
            "siglip_latency_ms": round(float(getattr(qa, "siglip_latency_ms", 0.0) or 0.0), 3),
            "total_pipeline_latency_ms": round(
                float(getattr(qa, "total_pipeline_latency_ms", 0.0) or getattr(qa, "latency_ms", 0.0)),
                3,
            ),
            "yolo_objects": list(getattr(qa, "yolo_objects", None) or []),
            "ocr_text": str(getattr(qa, "ocr_text", "") or "").strip(),
            "siglip_cues": list(getattr(qa, "siglip_cues", None) or []),
        }

    def close(self) -> None:
        for backend in self._backend_by_policy.values():
            try:
                backend.close()
            except Exception:
                pass
        self._backend_by_policy.clear()


def _write(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main() -> int:
    backend = WorkerBackend(prompt_version=2)
    _write({"ok": True, "type": "ready"})
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                msg_type = str(payload.get("type") or "query")
                if msg_type == "close":
                    _write({"ok": True, "type": "closed"})
                    return 0
                if msg_type != "query":
                    raise ValueError(f"Unsupported worker message type: {msg_type}")
                response = backend.query(payload)
                _write({"ok": True, "type": "query_result", "result": response})
            except Exception as exc:
                _write(
                    {
                        "ok": False,
                        "type": "error",
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
