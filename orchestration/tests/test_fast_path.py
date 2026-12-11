from __future__ import annotations

import threading
import time

import numpy as np
from pipeline.fast_path import FastPath, FastPathConfig
from pipeline.safety_arbiter import SafetyArbiter


class FakeSpeaker:
    def __init__(self):
        self.calls: list[tuple[str, int]] = []

    def speak(self, text: str, priority: int = 1) -> None:
        self.calls.append((text, priority))


def test_fast_path_simulation_loop_smoke(tmp_path):
    speaker = FakeSpeaker()
    arbiter = SafetyArbiter(speak_fn=speaker.speak)
    stop_event = threading.Event()

    fast_path = FastPath(
        arbiter=arbiter,
        hef_dir=tmp_path / "hef",
        stop_event=stop_event,
        config=FastPathConfig(loop_hz=30.0, simulate=True),
    )
    fast_path.start()
    time.sleep(0.35)
    stop_event.set()
    fast_path.join(timeout=2.0)

    assert fast_path.frames_processed >= 6
    assert fast_path.average_loop_ms() > 0
    assert len(speaker.calls) >= 1


def test_build_detections_direction_and_fallback_distance(tmp_path):
    speaker = FakeSpeaker()
    arbiter = SafetyArbiter(speak_fn=speaker.speak)

    fast_path = FastPath(
        arbiter=arbiter,
        hef_dir=tmp_path / "hef",
        stop_event=threading.Event(),
        config=FastPathConfig(simulate=True),
    )

    raw = {
        "detection_boxes": [
            [0.2, 0.05, 0.75, 0.30],  # normalized yxyx, left
            [80.0, 240.0, 260.0, 390.0],  # pixel yxyx, right
        ],
        "detection_classes": [0, 56],  # person, chair
        "detection_scores": [0.91, 0.88],
        "num_detections": 2,
    }

    detections = fast_path._build_detections(raw, depth_map=None, frame_shape=(400, 400))

    assert len(detections) == 2
    labels = {d.label for d in detections}
    directions = {d.direction for d in detections}
    assert labels == {"person", "chair"}
    assert "left" in directions
    assert "right" in directions
    assert all(d.distance_m is not None and d.distance_m > 0 for d in detections)


class _FakeCamera:
    def __init__(self) -> None:
        self.closed = False

    def read(self):
        return np.zeros((640, 640, 3), dtype=np.uint8)

    def close(self) -> None:
        self.closed = True


class _FakeYolo:
    def __init__(self) -> None:
        self.closed = False

    def infer(self, _frame):
        return {
            "detection_boxes": [[0.35, 0.35, 0.85, 0.85]],  # yxyx
            "detection_classes": [0],  # person
            "detection_scores": [0.97],
            "num_detections": 1,
        }

    def close(self) -> None:
        self.closed = True


class _FakeDepth:
    def __init__(self) -> None:
        self.closed = False

    def infer(self, _frame):
        depth = np.ones((64, 64), dtype=np.float32)
        depth *= np.linspace(0.2, 1.0, 64, dtype=np.float32)[None, :]
        depth[24:54, 24:54] = 0.15
        return depth

    def close(self) -> None:
        self.closed = True


def test_fast_path_hardware_loop_with_mocked_providers(tmp_path):
    speaker = FakeSpeaker()
    arbiter = SafetyArbiter(speak_fn=speaker.speak)
    stop_event = threading.Event()

    hef_dir = tmp_path / "hef"
    hef_dir.mkdir(parents=True)
    for name in ("yolov11n.hef", "scdepthv3.hef"):
        (hef_dir / name).touch()

    instances: dict[str, object] = {}

    def camera_factory(**_kwargs):
        cam = _FakeCamera()
        instances["camera"] = cam
        return cam

    def device_factory():
        return object()

    def yolo_factory(_device, _hef_path):
        model = _FakeYolo()
        instances["yolo"] = model
        return model

    def depth_factory(_device, _hef_path):
        model = _FakeDepth()
        instances["depth"] = model
        return model

    fast_path = FastPath(
        arbiter=arbiter,
        hef_dir=hef_dir,
        stop_event=stop_event,
        config=FastPathConfig(simulate=False, loop_hz=25.0),
        camera_factory=camera_factory,
        device_factory=device_factory,
        yolo_factory=yolo_factory,
        depth_factory=depth_factory,
    )

    fast_path.start()
    time.sleep(0.25)
    stop_event.set()
    fast_path.join(timeout=2.0)

    assert fast_path.frames_processed >= 3
    assert speaker.calls, "Expected at least one spoken safety alert in hardware mode"
    assert instances["camera"].closed is True
    assert instances["yolo"].closed is True
    assert instances["depth"].closed is True
