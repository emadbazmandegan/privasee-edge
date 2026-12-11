from __future__ import annotations

import random
from abc import ABC, abstractmethod
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np

from apps.runtime.config import ImageSourceConfig, ensure_python_paths
from apps.runtime.runtime_types import CaptureResult

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode uploaded image bytes.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _read_image(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class ImageSource(ABC):
    @abstractmethod
    def capture(
        self,
        *,
        image_bytes: bytes | None = None,
        image_name: str | None = None,
    ) -> CaptureResult:
        raise NotImplementedError

    def close(self) -> None:
        return None


class ManualPickerImageSource(ImageSource):
    def __init__(self, default_image_path: Path | None = None) -> None:
        self._default_image_path = (
            default_image_path.expanduser().resolve() if default_image_path else None
        )

    def capture(
        self,
        *,
        image_bytes: bytes | None = None,
        image_name: str | None = None,
    ) -> CaptureResult:
        if image_bytes is not None:
            frame = _decode_image_bytes(image_bytes)
            return CaptureResult(
                frame_rgb=frame,
                source="manual-upload",
                image_path=None,
                image_name=image_name or "uploaded_image",
            )

        if self._default_image_path is None:
            raise ValueError("Manual image source requires uploaded image bytes or --manual-image-path.")
        if not self._default_image_path.exists():
            raise FileNotFoundError(f"Manual image path not found: {self._default_image_path}")
        frame = _read_image(self._default_image_path)
        return CaptureResult(
            frame_rgb=frame,
            source="manual-path",
            image_path=self._default_image_path,
            image_name=self._default_image_path.name,
        )


class DemoImageSource(ImageSource):
    def __init__(self, images_dir: Path, *, seed: int | None = None) -> None:
        self._images_dir = images_dir.expanduser().resolve()
        if not self._images_dir.exists():
            raise FileNotFoundError(f"Demo images directory not found: {self._images_dir}")
        self._images = sorted(
            p
            for p in self._images_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in _IMAGE_EXTS
            and p.resolve().is_relative_to(self._images_dir)
        )
        if not self._images:
            raise RuntimeError(f"No images found in demo directory: {self._images_dir}")
        self._rng = random.Random(seed)
        self._by_relative: dict[str, Path] = {}
        self._by_name: dict[str, list[Path]] = {}
        for path in self._images:
            rel = path.relative_to(self._images_dir).as_posix()
            self._by_relative[rel] = path
            self._by_name.setdefault(path.name, []).append(path)

    def list_available_images(self) -> list[str]:
        return sorted(self._by_relative.keys())

    def resolve_image_path(self, image_name: str) -> Path | None:
        resolved = self._resolve_selected_image(image_name)
        if resolved is None:
            return None
        return resolved.expanduser().resolve()

    def _resolve_selected_image(self, raw: str) -> Path | None:
        selected = str(raw or "").strip()
        if not selected:
            return None
        selected = unquote(selected).strip().strip("\"'").replace("\\", "/")
        if not selected:
            return None

        images_root = self._images_dir.as_posix().rstrip("/")
        selected_no_lead = selected.lstrip("/")
        if selected.startswith(images_root):
            selected = selected[len(images_root) :].lstrip("/")
        elif selected_no_lead.startswith(images_root):
            selected = selected_no_lead[len(images_root) :].lstrip("/")
        else:
            selected = selected_no_lead

        # If client sent an absolute path-like value, try to map it into demo root.
        selected_path = Path(selected)
        if selected_path.is_absolute():
            try:
                selected = selected_path.resolve().relative_to(self._images_dir).as_posix()
            except Exception:
                selected = selected_path.name

        exact = self._by_relative.get(selected)
        if exact is not None:
            return exact
        by_name = self._by_name.get(selected)
        if by_name:
            return sorted(by_name)[0]

        # Best-effort suffix match for values that include extra path prefixes.
        selected_tail = selected.lstrip("/")
        for rel, path in self._by_relative.items():
            if rel == selected_tail or rel.endswith("/" + selected_tail):
                return path
        return None

    def capture(
        self,
        *,
        image_bytes: bytes | None = None,
        image_name: str | None = None,
    ) -> CaptureResult:
        if image_bytes is not None:
            frame = _decode_image_bytes(image_bytes)
            return CaptureResult(
                frame_rgb=frame,
                source="manual-upload",
                image_path=None,
                image_name=image_name or "uploaded_image",
            )
        selected_name = str(image_name or "").strip()
        selected = self._resolve_selected_image(selected_name)
        if selected is not None:
            path = selected
            source = "demo-selected"
        else:
            path = self._rng.choice(self._images)
            source = "demo-pool"
        if selected is None and selected_name:
            path = self._rng.choice(self._images)
            source = "demo-fallback"
        frame = _read_image(path)
        return CaptureResult(
            frame_rgb=frame,
            source=source,
            image_path=path,
            image_name=path.name,
        )


class SmartCameraImageSource(ImageSource):
    def __init__(
        self,
        *,
        camera_source: int | str,
        camera_type: str = "auto",
        width: int = 640,
        height: int = 640,
    ) -> None:
        ensure_python_paths()
        from pipeline.camera import CameraCapture

        self._camera = CameraCapture(
            source=camera_source,
            source_type=camera_type,
            width=width,
            height=height,
        )

    def capture(
        self,
        *,
        image_bytes: bytes | None = None,
        image_name: str | None = None,
    ) -> CaptureResult:
        _ = image_bytes, image_name
        frame = self._camera.read()
        if frame is None:
            raise RuntimeError("Smart camera capture returned no frame.")
        return CaptureResult(
            frame_rgb=np.asarray(frame, dtype=np.uint8),
            source="smart-camera",
            image_path=None,
            image_name="smart_camera_frame",
        )

    def close(self) -> None:
        self._camera.close()


def create_image_source(config: ImageSourceConfig) -> ImageSource:
    source = str(config.source).strip().lower()
    if source == "manual":
        return ManualPickerImageSource(default_image_path=config.manual_image_path)
    if source == "demo":
        return DemoImageSource(config.demo_images_dir, seed=config.demo_seed)
    if source == "smart-camera":
        return SmartCameraImageSource(
            camera_source=config.smart_camera_source,
            camera_type=config.smart_camera_type,
            width=config.smart_camera_width,
            height=config.smart_camera_height,
        )
    raise ValueError(f"Unsupported image source '{config.source}'.")
