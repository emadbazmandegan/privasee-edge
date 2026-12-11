"""
Camera capture module supporting USB webcams (cv2) and Raspberry Pi Camera (picamera2).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

log = logging.getLogger(__name__)

SourceType = Literal["auto", "usb", "rpi"]


def _load_picamera2_class():
    try:
        from picamera2 import Picamera2

        return Picamera2
    except Exception:
        candidates = [
            Path("/usr/lib/python3/dist-packages"),
            Path("/usr/local/lib/python3/dist-packages"),
            Path(f"/usr/lib/python{sys.version_info.major}.{sys.version_info.minor}/dist-packages"),
            Path(
                f"/usr/local/lib/python{sys.version_info.major}.{sys.version_info.minor}/dist-packages"
            ),
        ]
        for candidate in candidates:
            if candidate.exists() and str(candidate) not in sys.path:
                sys.path.append(str(candidate))
        from picamera2 import Picamera2

    return Picamera2


class CameraCapture:
    """Capture frames from a camera source.

    Args:
        source: Device index (int for USB), "rpi" string, or path to video file.
        width: Target frame width (frames are resized to this).
        height: Target frame height.
        source_type: "auto" detects based on *source*, "usb" forces cv2, "rpi" forces picamera2.
    """

    def __init__(
        self,
        source: int | str = 0,
        width: int = 640,
        height: int = 640,
        source_type: SourceType = "auto",
    ) -> None:
        self._width = width
        self._height = height
        self._cap: cv2.VideoCapture | None = None
        self._picam: object | None = None  # Picamera2 instance

        if source_type == "auto":
            source_type = "rpi" if source == "rpi" else "usb"

        if source_type == "rpi":
            self._init_rpi(width, height)
        else:
            self._init_cv2(source, width, height)

    def _init_cv2(self, source: int | str, width: int, height: int) -> None:
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera source: {source}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        log.info("Camera opened via cv2: source=%s %dx%d", source, width, height)

    def _init_rpi(self, width: int, height: int) -> None:
        try:
            Picamera2 = _load_picamera2_class()
        except Exception as exc:
            raise RuntimeError(
                "picamera2 not installed; cannot use rpi camera source. "
                "Install python3-picamera2 on the host."
            ) from exc

        try:
            picam = Picamera2()
            config = picam.create_preview_configuration(
                main={"size": (width, height), "format": "RGB888"},
                buffer_count=4,
            )
            picam.configure(config)
            picam.start()
        except Exception as exc:
            raise RuntimeError(
                "Failed to initialize Raspberry Pi camera module. "
                "Check ribbon connection and verify `libcamera-hello` works."
            ) from exc

        self._picam = picam
        log.info("Camera opened via picamera2: %dx%d", width, height)

    def read(self) -> np.ndarray | None:
        """Return an RGB uint8 frame of shape (height, width, 3), or None on failure."""
        if self._picam is not None:
            try:
                frame = self._picam.capture_array("main")  # type: ignore[union-attr]
            except Exception as exc:
                log.warning("picamera2 capture failed: %s", exc)
                return None
            if frame is None:
                return None
            if frame.ndim == 3 and frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
            if frame.shape[:2] != (self._height, self._width):
                frame = cv2.resize(frame, (self._width, self._height))
            return frame

        if self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return None
            # cv2 returns BGR — convert to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if frame.shape[:2] != (self._height, self._width):
                frame = cv2.resize(frame, (self._width, self._height))
            return frame

        return None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._picam is not None:
            self._picam.stop()  # type: ignore[union-attr]
            self._picam = None
