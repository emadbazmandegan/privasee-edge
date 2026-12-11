"""
Fast path loop for hazard detections.

Supports:
  - simulation mode for local development and tests
  - hardware mode camera + Hailo inference wiring
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from pipeline.safety_arbiter import Detection, SafetyArbiter
from pipeline.yolo_postprocess import COCO_80_LABELS

FAST_PATH_REQUIRED_HEFS = ("yolov11n.hef", "scdepthv3.hef")
log = logging.getLogger(__name__)

CameraFactory = Callable[..., Any]
DeviceFactory = Callable[[], Any]
ModelFactory = Callable[[Any, Path], Any]


@dataclass
class FastPathConfig:
    loop_hz: float = 15.0
    simulate: bool = True
    camera_source: int | str = 0
    camera_source_type: str = "auto"
    camera_width: int = 640
    camera_height: int = 640
    min_detection_score: float = 0.35
    depth_near_is_small: bool = True


class FastPath(threading.Thread):
    def __init__(
        self,
        arbiter: SafetyArbiter,
        hef_dir: Path,
        stop_event: threading.Event,
        config: FastPathConfig | None = None,
        labels: Sequence[str] | None = None,
        camera_factory: CameraFactory | None = None,
        device_factory: DeviceFactory | None = None,
        yolo_factory: ModelFactory | None = None,
        depth_factory: ModelFactory | None = None,
    ) -> None:
        super().__init__(name="fast-path", daemon=True)
        self._arbiter = arbiter
        self._hef_dir = Path(hef_dir)
        self._stop_event = stop_event
        self.config = config or FastPathConfig()
        self._labels = list(labels) if labels is not None else COCO_80_LABELS

        self._camera_factory = camera_factory
        self._device_factory = device_factory
        self._yolo_factory = yolo_factory
        self._depth_factory = depth_factory

        self.frames_processed = 0
        self.total_loop_time_s = 0.0
        self._sim_index = 0
        self._hardware_warned = False

        self._camera: Any | None = None
        self._yolo_model: Any | None = None
        self._depth_model: Any | None = None

    def average_loop_ms(self) -> float:
        if self.frames_processed == 0:
            return 0.0
        return (self.total_loop_time_s / self.frames_processed) * 1000.0

    def validate_assets(self) -> list[Path]:
        missing: list[Path] = []
        for hef_name in FAST_PATH_REQUIRED_HEFS:
            hef_path = self._hef_dir / hef_name
            if not hef_path.exists():
                missing.append(hef_path)
        return missing

    def _simulated_detections(self) -> Iterable[Detection]:
        frame = self._sim_index % 8
        self._sim_index += 1

        if frame == 0:
            return []
        if frame == 1:
            return [
                Detection("chair", 0.90, distance_m=1.3, direction="left", bbox=(0.1, 0.2, 0.3, 0.6))
            ]
        if frame == 2:
            return [
                Detection("person", 0.95, distance_m=2.0, direction="ahead", bbox=(0.3, 0.1, 0.7, 0.9))
            ]
        if frame == 3:
            return [
                Detection("step", 0.93, distance_m=0.4, direction="ahead", bbox=(0.45, 0.7, 0.65, 0.95))
            ]
        if frame == 4:
            return [
                Detection("door", 0.88, distance_m=2.8, direction="right", bbox=(0.7, 0.1, 0.95, 0.9))
            ]
        if frame == 5:
            return [
                Detection("bag", 0.84, distance_m=1.0, direction="ahead", bbox=(0.4, 0.5, 0.55, 0.8))
            ]
        if frame == 6:
            return [
                Detection("table", 0.86, distance_m=1.4, direction="right", bbox=(0.62, 0.4, 0.95, 0.9))
            ]
        return []

    def _ensure_hardware_factories(self) -> None:
        if (
            self._camera_factory is not None
            and self._device_factory is not None
            and self._yolo_factory is not None
            and self._depth_factory is not None
        ):
            return

        try:
            from pipeline.camera import CameraCapture
            from pipeline.hailo_models import SCDepthV3Model, SharedHailoDevice, YoloV11nModel
        except ImportError as exc:
            raise RuntimeError(
                "Hardware mode requires camera and Hailo runtime dependencies; "
                "run with --mode simulate if unavailable."
            ) from exc

        self._camera_factory = self._camera_factory or CameraCapture
        self._device_factory = self._device_factory or SharedHailoDevice
        self._yolo_factory = self._yolo_factory or YoloV11nModel
        self._depth_factory = self._depth_factory or SCDepthV3Model

    def _init_hardware(self) -> None:
        self._ensure_hardware_factories()
        assert self._camera_factory is not None
        assert self._device_factory is not None
        assert self._yolo_factory is not None
        assert self._depth_factory is not None

        self._camera = self._camera_factory(
            source=self.config.camera_source,
            width=self.config.camera_width,
            height=self.config.camera_height,
            source_type=self.config.camera_source_type,
        )
        device = self._device_factory()
        self._yolo_model = self._yolo_factory(device, self._hef_dir / FAST_PATH_REQUIRED_HEFS[0])
        self._depth_model = self._depth_factory(device, self._hef_dir / FAST_PATH_REQUIRED_HEFS[1])

    def _close_resource(self, obj: Any | None) -> None:
        if obj is None:
            return
        close = getattr(obj, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                log.warning("Hardware resource close failed: %s", exc)

    def _shutdown_hardware(self) -> None:
        self._close_resource(self._yolo_model)
        self._close_resource(self._depth_model)
        self._close_resource(self._camera)
        self._yolo_model = None
        self._depth_model = None
        self._camera = None

    @staticmethod
    def _normalize_bbox(
        box_yxyx: Sequence[float],
        frame_shape: tuple[int, int],
    ) -> tuple[float, float, float, float]:
        frame_h, frame_w = frame_shape
        y1, x1, y2, x2 = [float(v) for v in box_yxyx[:4]]

        normalized = max(abs(y1), abs(x1), abs(y2), abs(x2)) <= 1.5
        if not normalized:
            y1 /= max(frame_h, 1)
            y2 /= max(frame_h, 1)
            x1 /= max(frame_w, 1)
            x2 /= max(frame_w, 1)

        nx1 = float(np.clip(min(x1, x2), 0.0, 1.0))
        ny1 = float(np.clip(min(y1, y2), 0.0, 1.0))
        nx2 = float(np.clip(max(x1, x2), 0.0, 1.0))
        ny2 = float(np.clip(max(y1, y2), 0.0, 1.0))
        return (nx1, ny1, nx2, ny2)

    @staticmethod
    def _direction_from_bbox(bbox_xyxy_norm: tuple[float, float, float, float]) -> str:
        x1, _y1, x2, _y2 = bbox_xyxy_norm
        center = (x1 + x2) * 0.5
        if center < 0.33:
            return "left"
        if center > 0.66:
            return "right"
        return "ahead"

    def _distance_from_depth_map(
        self,
        bbox_xyxy_norm: tuple[float, float, float, float],
        depth_map: np.ndarray | None,
    ) -> float | None:
        if depth_map is None:
            return None

        depth_2d = np.asarray(depth_map, dtype=np.float32)
        depth_2d = np.squeeze(depth_2d)
        if depth_2d.ndim != 2 or depth_2d.size == 0:
            return None

        map_h, map_w = depth_2d.shape
        x1 = int(max(0, min(map_w - 1, math.floor(bbox_xyxy_norm[0] * map_w))))
        y1 = int(max(0, min(map_h - 1, math.floor(bbox_xyxy_norm[1] * map_h))))
        x2 = int(max(x1 + 1, min(map_w, math.ceil(bbox_xyxy_norm[2] * map_w))))
        y2 = int(max(y1 + 1, min(map_h, math.ceil(bbox_xyxy_norm[3] * map_h))))

        patch = depth_2d[y1:y2, x1:x2]
        patch_finite = patch[np.isfinite(patch)]
        if patch_finite.size < 4:
            return None

        all_finite = depth_2d[np.isfinite(depth_2d)]
        if all_finite.size < 32:
            return None

        lo, hi = np.percentile(all_finite, [5.0, 95.0])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return None

        near_value = float(np.percentile(patch_finite, 20.0))
        depth_pos = float(np.clip((near_value - lo) / (hi - lo), 0.0, 1.0))
        closeness = 1.0 - depth_pos if self.config.depth_near_is_small else depth_pos

        # Map relative depth to a conservative safety distance range in meters.
        distance_m = 0.4 + (1.0 - closeness) * 3.6
        return round(distance_m, 2)

    @staticmethod
    def _distance_from_bbox_area(bbox_xyxy_norm: tuple[float, float, float, float]) -> float:
        x1, y1, x2, y2 = bbox_xyxy_norm
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area >= 0.30:
            return 0.5
        if area >= 0.18:
            return 0.8
        if area >= 0.10:
            return 1.2
        if area >= 0.05:
            return 1.8
        if area >= 0.02:
            return 2.8
        return 4.0

    def _build_detections(
        self,
        raw_detections: dict[str, Any],
        depth_map: np.ndarray | None,
        frame_shape: tuple[int, int],
    ) -> list[Detection]:
        boxes = raw_detections.get("detection_boxes", []) or []
        class_ids = raw_detections.get("detection_classes", []) or []
        scores = raw_detections.get("detection_scores", []) or []

        n = min(
            int(raw_detections.get("num_detections", 0)),
            len(boxes),
            len(class_ids),
            len(scores),
        )
        if n <= 0:
            return []

        detections: list[Detection] = []
        for i in range(n):
            score = float(scores[i])
            if score < self.config.min_detection_score:
                continue

            class_id = int(class_ids[i])
            label = self._labels[class_id] if 0 <= class_id < len(self._labels) else f"class_{class_id}"

            bbox_norm = self._normalize_bbox(boxes[i], frame_shape)
            direction = self._direction_from_bbox(bbox_norm)
            distance_m = self._distance_from_depth_map(bbox_norm, depth_map)
            if distance_m is None:
                distance_m = self._distance_from_bbox_area(bbox_norm)

            detections.append(
                Detection(
                    label=label,
                    confidence=score,
                    distance_m=distance_m,
                    direction=direction,
                    bbox=bbox_norm,
                )
            )

        detections.sort(key=lambda det: det.distance_m if det.distance_m is not None else 999.0)
        return detections

    def _hardware_detections(self) -> list[Detection]:
        if self._camera is None or self._yolo_model is None:
            return []

        frame = self._camera.read()
        if frame is None:
            return []

        raw = self._yolo_model.infer(frame)

        depth_map: np.ndarray | None = None
        if self._depth_model is not None:
            try:
                depth_map = self._depth_model.infer(frame)
            except Exception as exc:  # pragma: no cover - hardware/runtime dependent
                if not self._hardware_warned:
                    log.warning("Depth inference failed; using bbox area fallback: %s", exc)
                    self._hardware_warned = True

        return self._build_detections(raw, depth_map, frame.shape[:2])

    def run(self) -> None:
        interval_s = 1.0 / max(self.config.loop_hz, 1.0)
        if not self.config.simulate:
            missing = self.validate_assets()
            if missing:
                raise FileNotFoundError(
                    f"Missing HEFs for fast path: {', '.join(str(p) for p in missing)}"
                )
            self._init_hardware()

        try:
            while not self._stop_event.is_set():
                start = time.perf_counter()
                detections: Iterable[Detection]
                if self.config.simulate:
                    detections = self._simulated_detections()
                else:
                    detections = self._hardware_detections()

                self._arbiter.process_detections(list(detections))
                elapsed = time.perf_counter() - start
                self.frames_processed += 1
                self.total_loop_time_s += elapsed

                sleep_s = interval_s - elapsed
                if sleep_s > 0:
                    self._stop_event.wait(sleep_s)
        finally:
            if not self.config.simulate:
                self._shutdown_hardware()
