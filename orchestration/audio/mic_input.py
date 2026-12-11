from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from shutil import which


@dataclass(frozen=True)
class MicCaptureConfig:
    output_path: Path
    duration_s: float = 4.0
    sample_rate_hz: int = 16_000
    channels: int = 1
    sample_format: str = "S16_LE"
    capture_device: str | None = None
    arecord_binary: Path = Path("/usr/bin/arecord")


def _resolve_binary(path: Path) -> Path:
    candidate = path.expanduser()
    if candidate.exists():
        return candidate
    alt = which(str(path))
    if alt:
        return Path(alt)
    raise FileNotFoundError(f"Audio binary not found: {path}")


def build_arecord_command(config: MicCaptureConfig) -> list[str]:
    if config.duration_s <= 0:
        raise ValueError("Mic duration must be > 0 seconds")
    if config.sample_rate_hz <= 0:
        raise ValueError("Mic sample rate must be > 0")
    if config.channels <= 0:
        raise ValueError("Mic channels must be > 0")

    duration_rounded = max(1, int(math.ceil(config.duration_s)))
    cmd = [
        str(config.arecord_binary.expanduser()),
        "-q",
        "-d",
        str(duration_rounded),
        "-f",
        config.sample_format,
        "-r",
        str(config.sample_rate_hz),
        "-c",
        str(config.channels),
        "-t",
        "wav",
    ]
    if config.capture_device:
        cmd.extend(["-D", config.capture_device])
    cmd.append(str(config.output_path.expanduser().resolve()))
    return cmd


def capture_wav_from_mic(config: MicCaptureConfig) -> Path:
    output_path = config.output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_arecord_command(config)
    proc = subprocess.run(
        cmd,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=max(5.0, config.duration_s + 5.0),
    )
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        raise RuntimeError(f"Mic capture failed with code {proc.returncode}: {stderr}")
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Mic capture produced no audio file: {output_path}")
    return output_path


def list_audio_devices(
    *,
    playback_binary: Path = Path("/usr/bin/aplay"),
    capture_binary: Path = Path("/usr/bin/arecord"),
) -> dict[str, str]:
    def _run(binary: Path, flag: str) -> str:
        try:
            resolved = _resolve_binary(binary)
        except FileNotFoundError as exc:
            return str(exc)
        proc = subprocess.run(
            [str(resolved), flag],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )
        return (proc.stdout or "").strip()

    return {
        "playback": _run(playback_binary, "-l"),
        "capture": _run(capture_binary, "-l"),
    }
