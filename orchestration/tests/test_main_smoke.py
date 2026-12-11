from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from pipeline.main import parse_camera_source


def test_main_simulate_smoke():
    root = Path(__file__).resolve().parent.parent
    cmd = [
        sys.executable,
        str(root / "pipeline" / "main.py"),
        "--mode",
        "simulate",
        "--tts-backend",
        "stdout",
        "--duration",
        "0.6",
        "--command",
        "describe the scene",
    ]
    result = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "Vision Assist started" in result.stdout
    assert "Vision Assist stopped" in result.stdout


def test_parse_camera_source_numeric():
    assert parse_camera_source("0") == 0
    assert parse_camera_source("2") == 2


def test_parse_camera_source_text():
    assert parse_camera_source("rpi") == "rpi"
    assert parse_camera_source("/dev/video0") == "/dev/video0"


def test_main_smart_only_simulate_with_media(tmp_path):
    root = Path(__file__).resolve().parent.parent
    image_path = tmp_path / "smart_media.png"
    img = np.zeros((120, 180, 3), dtype=np.uint8)
    img[:, :] = (40, 120, 200)
    cv2.imwrite(str(image_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    cmd = [
        sys.executable,
        str(root / "pipeline" / "main.py"),
        "--mode",
        "simulate",
        "--tts-backend",
        "stdout",
        "--smart-only",
        "--smart-media",
        str(image_path),
        "--duration",
        "0.3",
        "--command",
        "describe the scene",
    ]
    result = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "smart-only mode" in result.stdout
    assert "[response]" in result.stdout


def test_main_smart_camera_ingest_with_video_source(tmp_path):
    root = Path(__file__).resolve().parent.parent
    video_path = tmp_path / "camera_source.avi"

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        8.0,
        (160, 120),
    )
    assert writer.isOpened()
    for i in range(6):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[:, :] = (20 + i * 10, 80, 180)
        writer.write(frame)
    writer.release()

    cmd = [
        sys.executable,
        str(root / "pipeline" / "main.py"),
        "--mode",
        "simulate",
        "--tts-backend",
        "stdout",
        "--smart-only",
        "--smart-camera",
        "--smart-camera-source",
        str(video_path),
        "--smart-camera-type",
        "usb",
        "--smart-camera-refresh-per-command",
        "--duration",
        "0.3",
        "--command",
        "describe the scene",
    ]
    result = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "smart-only mode" in result.stdout
    assert "Simulation scene summary:" in result.stdout
