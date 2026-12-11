from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from apps.runtime.image_source import DemoImageSource


def _write_image(path: Path, rgb: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = np.zeros((8, 8, 3), dtype=np.uint8)
    bgr[:, :, 0] = rgb[2]
    bgr[:, :, 1] = rgb[1]
    bgr[:, :, 2] = rgb[0]
    assert cv2.imwrite(str(path), bgr)


def _encode_png_bytes(rgb: tuple[int, int, int]) -> bytes:
    bgr = np.zeros((8, 8, 3), dtype=np.uint8)
    bgr[:, :, 0] = rgb[2]
    bgr[:, :, 1] = rgb[1]
    bgr[:, :, 2] = rgb[0]
    ok, encoded = cv2.imencode(".png", bgr)
    assert ok
    return encoded.tobytes()


def test_demo_image_source_prefers_uploaded_bytes(tmp_path: Path):
    _write_image(tmp_path / "setA" / "img_a.png", (255, 0, 0))
    source = DemoImageSource(tmp_path)
    uploaded = source.capture(image_bytes=_encode_png_bytes((0, 0, 255)), image_name="upload.png")
    assert uploaded.source == "manual-upload"
    assert uploaded.image_path is None
    assert uploaded.image_name == "upload.png"


def test_demo_image_source_selects_by_relative_path(tmp_path: Path):
    _write_image(tmp_path / "setA" / "img_a.png", (255, 0, 0))
    _write_image(tmp_path / "setB" / "img_b.png", (0, 255, 0))
    source = DemoImageSource(tmp_path)

    available = source.list_available_images()
    assert "setA/img_a.png" in available
    assert "setB/img_b.png" in available

    selected = source.capture(image_name="setB/img_b.png")
    assert selected.source == "demo-selected"
    assert selected.image_path is not None
    assert selected.image_path.name == "img_b.png"


def test_demo_image_source_selects_by_unique_basename(tmp_path: Path):
    _write_image(tmp_path / "setA" / "front.jpg", (0, 0, 255))
    source = DemoImageSource(tmp_path)
    selected = source.capture(image_name="front.jpg")
    assert selected.source == "demo-selected"
    assert selected.image_path is not None
    assert selected.image_path.name == "front.jpg"


def test_demo_image_source_rejects_unknown_selected_name(tmp_path: Path):
    _write_image(tmp_path / "setA" / "front.jpg", (0, 0, 255))
    source = DemoImageSource(tmp_path)
    selected = source.capture(image_name="missing.jpg")
    assert selected.source == "demo-fallback"
    assert selected.image_path is not None


def test_demo_image_source_accepts_url_encoded_path(tmp_path: Path):
    _write_image(tmp_path / "setA" / "img x.jpg", (10, 20, 30))
    source = DemoImageSource(tmp_path)
    selected = source.capture(image_name="setA%2Fimg%20x.jpg")
    assert selected.source == "demo-selected"
    assert selected.image_path is not None
    assert selected.image_path.name == "img x.jpg"
