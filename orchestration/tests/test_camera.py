"""Tests for CameraCapture — mock cv2, no hardware required."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from pipeline.camera import CameraCapture


def _make_mock_videocapture(width=640, height=640):
    """Create a mock cv2.VideoCapture that returns synthetic frames."""
    cap = MagicMock()
    cap.isOpened.return_value = True
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    cap.read.return_value = (True, frame)
    return cap


@patch("pipeline.camera.cv2")
def test_usb_camera_returns_rgb_frame(mock_cv2):
    mock_cap = _make_mock_videocapture()
    mock_cv2.VideoCapture.return_value = mock_cap
    mock_cv2.COLOR_BGR2RGB = 4
    mock_cv2.cvtColor.side_effect = lambda f, _: f  # passthrough

    cam = CameraCapture(source=0, width=640, height=640, source_type="usb")
    frame = cam.read()

    assert frame is not None
    assert frame.shape == (640, 640, 3)
    mock_cv2.cvtColor.assert_called_once()
    cam.close()


@patch("pipeline.camera.cv2")
def test_usb_camera_returns_none_on_failure(mock_cv2):
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (False, None)
    mock_cv2.VideoCapture.return_value = mock_cap

    cam = CameraCapture(source=0, source_type="usb")
    frame = cam.read()
    assert frame is None
    cam.close()


@patch("pipeline.camera.cv2")
def test_usb_camera_resizes_if_needed(mock_cv2):
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    # Return a frame that's the wrong size
    wrong_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    mock_cap.read.return_value = (True, wrong_frame)
    mock_cv2.VideoCapture.return_value = mock_cap
    mock_cv2.COLOR_BGR2RGB = 4
    mock_cv2.cvtColor.side_effect = lambda f, _: f
    resized = np.zeros((640, 640, 3), dtype=np.uint8)
    mock_cv2.resize.return_value = resized

    cam = CameraCapture(source=0, width=640, height=640, source_type="usb")
    frame = cam.read()
    assert frame is not None
    mock_cv2.resize.assert_called_once()
    cam.close()


@patch("pipeline.camera.cv2")
def test_close_releases_capture(mock_cv2):
    mock_cap = _make_mock_videocapture()
    mock_cv2.VideoCapture.return_value = mock_cap

    cam = CameraCapture(source=0, source_type="usb")
    cam.close()
    mock_cap.release.assert_called_once()


@patch("pipeline.camera._load_picamera2_class")
def test_rpi_camera_missing_picamera2_raises(mock_loader):
    mock_loader.side_effect = RuntimeError("missing")
    with pytest.raises(RuntimeError, match="picamera2 not installed"):
        CameraCapture(source="rpi", source_type="rpi")


@patch("pipeline.camera._load_picamera2_class")
def test_rpi_camera_reads_frame_and_closes(mock_loader):
    instances: list[object] = []

    class _FakePicamera2:
        def __init__(self) -> None:
            self.started = False
            self.stopped = False
            instances.append(self)

        def create_preview_configuration(self, **_kwargs):
            return {"ok": True}

        def configure(self, _cfg):
            return None

        def start(self):
            self.started = True

        def capture_array(self, _stream):
            return np.zeros((640, 640, 3), dtype=np.uint8)

        def stop(self):
            self.stopped = True

    mock_loader.return_value = _FakePicamera2

    cam = CameraCapture(source="rpi", source_type="rpi", width=640, height=640)
    frame = cam.read()
    assert frame is not None
    assert frame.shape == (640, 640, 3)
    cam.close()
    assert len(instances) == 1
    assert getattr(instances[0], "started") is True
    assert getattr(instances[0], "stopped") is True
