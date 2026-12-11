from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from apps.runtime.experiment1_bridge import Experiment1WorkerClient
from apps.runtime.image_source import ImageSource
from apps.runtime.pipeline import AudioRecorderLike, STTEngineLike, TTSEngineLike, _normalize_text
from apps.runtime.runtime_types import PipelineResult


class Experiment1CycleRunner:
    def __init__(
        self,
        *,
        image_source: ImageSource,
        audio_recorder: AudioRecorderLike,
        stt_engine: STTEngineLike,
        tts_output: TTSEngineLike | None,
    ) -> None:
        self._image_source = image_source
        self._audio_recorder = audio_recorder
        self._stt_engine = stt_engine
        self._tts = tts_output
        self._worker = Experiment1WorkerClient()

    def close(self) -> None:
        self._worker.close()

    def run_cycle(
        self,
        *,
        image_bytes: bytes | None = None,
        image_name: str | None = None,
        policy: str = "A",
    ) -> PipelineResult:
        started = datetime.now(UTC)
        t_all = perf_counter()
        latencies: dict[str, float] = {}
        capture_source = ""
        capture_name = ""
        capture_path: Path | None = None
        audio_path: Path | None = None
        transcript = ""
        answer = ""
        metadata: dict[str, object] = {
            "backend_mode": "experiment1",
            "experiment1_policy": str(policy or "A").strip().upper(),
        }

        try:
            t_capture = perf_counter()
            capture = self._image_source.capture(image_bytes=image_bytes, image_name=image_name)
            latencies["capture_image_ms"] = (perf_counter() - t_capture) * 1000.0
            capture_source = capture.source
            capture_name = capture.image_name or ""
            capture_path = capture.image_path

            t_audio = perf_counter()
            audio = self._audio_recorder.capture()
            latencies["capture_audio_ms"] = (perf_counter() - t_audio) * 1000.0
            audio_path = audio.wav_path

            stt_result = self._stt_engine.transcribe_file(audio.wav_path)
            transcript = _normalize_text(getattr(stt_result, "text", ""))
            latencies["stt_ms"] = float(getattr(stt_result, "latency_ms", 0.0) or 0.0)
            metadata["stt_backend"] = str(getattr(stt_result, "backend", ""))

            worker_result = self._worker.query(
                question=transcript,
                policy=policy,
                image_path=capture_path,
                image_bytes=image_bytes if capture_path is None else None,
                frame_rgb=capture.frame_rgb if capture_path is None and image_bytes is None else None,
            )
            answer = _normalize_text(worker_result.get("answer", ""))
            latencies["vlm_ms"] = float(worker_result.get("vlm_latency_ms", 0.0) or 0.0)
            latencies["yolo_ms"] = float(worker_result.get("yolo_latency_ms", 0.0) or 0.0)
            latencies["ocr_ms"] = float(worker_result.get("ocr_latency_ms", 0.0) or 0.0)
            latencies["siglip_ms"] = float(worker_result.get("siglip_latency_ms", 0.0) or 0.0)
            latencies["backend_total_ms"] = float(
                worker_result.get("total_pipeline_latency_ms", 0.0) or 0.0
            )
            metadata["vlm_backend"] = "experiment1_worker"
            metadata["vlm_route"] = str(worker_result.get("answering_mode", "direct"))
            metadata["experiment1_image_path"] = worker_result.get("image_path")
            metadata["experiment1_yolo_objects"] = list(worker_result.get("yolo_objects", []) or [])
            metadata["experiment1_ocr_text"] = str(worker_result.get("ocr_text", "") or "")
            metadata["experiment1_siglip_cues"] = list(worker_result.get("siglip_cues", []) or [])

            if self._tts is not None:
                t_tts = perf_counter()
                self._tts.speak(answer, priority=1)
                latencies["tts_enqueue_ms"] = (perf_counter() - t_tts) * 1000.0

            latencies["total_ms"] = (perf_counter() - t_all) * 1000.0
            finished = datetime.now(UTC)
            return PipelineResult(
                success=True,
                capture_source=capture_source,
                image_name=capture_name,
                image_path=capture_path,
                audio_path=audio_path,
                stt_text=transcript,
                vlm_prompt=f"experiment1 policy={metadata['experiment1_policy']}",
                vlm_answer=answer,
                latency_ms=latencies,
                metadata=metadata,
                started_at=started,
                finished_at=finished,
            )
        except Exception as exc:
            latencies["total_ms"] = (perf_counter() - t_all) * 1000.0
            finished = datetime.now(UTC)
            return PipelineResult(
                success=False,
                capture_source=capture_source,
                image_name=capture_name,
                image_path=capture_path,
                audio_path=audio_path,
                stt_text=transcript,
                vlm_prompt=f"experiment1 policy={metadata['experiment1_policy']}",
                vlm_answer=answer,
                error=str(exc),
                latency_ms=latencies,
                metadata=metadata,
                started_at=started,
                finished_at=finished,
            )
        finally:
            self._worker.close()
