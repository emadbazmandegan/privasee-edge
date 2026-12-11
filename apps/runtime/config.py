from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ORCHESTRATION_ROOT = PROJECT_ROOT / "orchestration"
VISION_ROOT = PROJECT_ROOT / "vision"


def ensure_python_paths() -> None:
    if str(ORCHESTRATION_ROOT) not in sys.path:
        sys.path.insert(0, str(ORCHESTRATION_ROOT))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))


def default_parakeet_model_path() -> Path:
    hf_snapshots_dir = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--istupakov--parakeet-tdt-0.6b-v2-onnx"
        / "snapshots"
    )
    if hf_snapshots_dir.exists():
        snapshots = sorted(p for p in hf_snapshots_dir.iterdir() if p.is_dir())
        if snapshots:
            return snapshots[-1]
    return PROJECT_ROOT / "stt" / "models" / "parakeet-tdt-0.6b-v2-onnx"


def parse_camera_source(raw: str) -> int | str:
    value = str(raw).strip()
    if value.lower() == "rpi":
        return "rpi"
    try:
        return int(value)
    except ValueError:
        return value


@dataclass
class ImageSourceConfig:
    source: Literal["manual", "smart-camera", "demo"] = "manual"
    manual_image_path: Path | None = None
    demo_images_dir: Path = PROJECT_ROOT / "examples" / "scenes"
    demo_seed: int | None = None
    smart_camera_source: int | str = "rpi"
    smart_camera_type: Literal["auto", "usb", "rpi"] = "auto"
    smart_camera_width: int = 640
    smart_camera_height: int = 640


@dataclass
class AudioInputConfig:
    stt_backend: str = "mock"
    stt_model_path: Path = field(default_factory=default_parakeet_model_path)
    stt_language: str | None = None
    stt_use_vad: bool = False
    mic_duration_s: float = 4.0
    mic_device: str | None = None
    mic_rate_hz: int = 16_000
    mic_channels: int = 1
    mic_format: str = "S16_LE"
    mic_arecord_bin: Path = Path("/usr/bin/arecord")
    mic_output_dir: Path | None = None


@dataclass
class TTSConfig:
    enabled: bool = True
    backend: Literal["piper", "stdout"] = "piper"
    voice: str = "amy-low"
    model_path: Path | None = None
    piper_binary: Path | None = None
    playback_binary: Path = Path("/usr/bin/aplay")
    speaker_device: str | None = None


@dataclass
class VLMConfig:
    mode: Literal["simulate", "hardware", "vizcap"] = "simulate"
    hef_dir: Path = VISION_ROOT / "models" / "hef"
    vlm_hef_path: Path | None = VISION_ROOT / "models" / "hef" / "qwen2_vl_2b_instruct.hef"
    faces_dir: Path = VISION_ROOT / "models" / "faces"
    qa_profile: str = "latency"
    question_prefix: str = "User question (from speech):"
    base_prompt_template: str = (
        "Answer the user's visual question using the image only. "
        "Be concise, factual, and avoid meta-commentary."
    )
    force_route: str = "open"
    vizcap_fallback_mode: Literal["safe", "aggressive", "none"] = "safe"
    vizcap_use_yolo: bool = False
    vizcap_use_ocr: bool = False


@dataclass
class WebUIConfig:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass
class HeadlessConfig:
    max_cycles: int = 0
    once: bool = False


@dataclass
class RuntimeBehaviorConfig:
    preload_models: bool = True
    autowarm: bool = True
    fail_fast_on_startup_error: bool = True
    shutdown_drain_timeout_s: float = 3.0


@dataclass
class AppConfig:
    image: ImageSourceConfig = field(default_factory=ImageSourceConfig)
    audio: AudioInputConfig = field(default_factory=AudioInputConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    web: WebUIConfig = field(default_factory=WebUIConfig)
    headless: HeadlessConfig = field(default_factory=HeadlessConfig)
    runtime: RuntimeBehaviorConfig = field(default_factory=RuntimeBehaviorConfig)
