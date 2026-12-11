from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _launcher_path() -> Path:
    return _project_root() / "apps" / "launcher.py"


def test_apps_launcher_list_profiles():
    cmd = [sys.executable, str(_launcher_path()), "list"]
    result = subprocess.run(cmd, cwd=_project_root(), capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "simulate_stdout_quick" in result.stdout


def test_apps_launcher_profile_dry_run():
    cmd = [
        sys.executable,
        str(_launcher_path()),
        "--python",
        sys.executable,
        "profile",
        "simulate_stdout_quick",
        "--dry-run",
    ]
    result = subprocess.run(cmd, cwd=_project_root(), capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "orchestration/pipeline/main.py" in result.stdout
    assert "--mode simulate" in result.stdout


def test_apps_launcher_run_dry_run():
    cmd = [
        sys.executable,
        str(_launcher_path()),
        "--python",
        sys.executable,
        "run",
        "--dry-run",
        "--",
        "--mode",
        "simulate",
        "--duration",
        "0.2",
        "--tts-backend",
        "stdout",
    ]
    result = subprocess.run(cmd, cwd=_project_root(), capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "orchestration/pipeline/main.py" in result.stdout
    assert "--duration 0.2" in result.stdout


def test_apps_launcher_ui_dry_run():
    cmd = [
        sys.executable,
        str(_launcher_path()),
        "--python",
        sys.executable,
        "ui",
        "--dry-run",
        "--",
        "--runtime-mode",
        "simulate",
        "--image-source",
        "manual",
        "--host",
        "127.0.0.1",
        "--port",
        "8001",
    ]
    result = subprocess.run(cmd, cwd=_project_root(), capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "apps/runtime/main.py" in result.stdout
    assert " ui " in f" {result.stdout} "


def test_apps_launcher_headless_dry_run():
    cmd = [
        sys.executable,
        str(_launcher_path()),
        "--python",
        sys.executable,
        "headless",
        "--dry-run",
        "--",
        "--runtime-mode",
        "simulate",
        "--image-source",
        "demo",
        "--max-cycles",
        "1",
    ]
    result = subprocess.run(cmd, cwd=_project_root(), capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "apps/runtime/main.py" in result.stdout
    assert " headless " in f" {result.stdout} "
