#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from apps.runtime.config import AppConfig, ensure_python_paths, parse_camera_source
from apps.runtime.headless_app import run_headless
from apps.runtime.web_app import run_ui_server

ensure_python_paths()
from stt.factory import supported_backends  # noqa: E402


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runtime-mode", choices=("simulate", "hardware", "vizcap"), default="simulate")

    parser.add_argument(
        "--image-source",
        choices=("manual", "smart-camera", "demo"),
        default="manual",
        help="image source: manual upload/path, smart camera, or random demo image pool",
    )
    parser.add_argument("--manual-image-path", type=Path, default=None)
    parser.add_argument("--demo-images-dir", type=Path, default=None)
    parser.add_argument("--demo-seed", type=int, default=None)
    parser.add_argument("--smart-camera-source", default="rpi")
    parser.add_argument("--smart-camera-type", choices=("auto", "usb", "rpi"), default="auto")
    parser.add_argument("--smart-camera-width", type=int, default=640)
    parser.add_argument("--smart-camera-height", type=int, default=640)

    parser.add_argument("--stt-backend", choices=supported_backends(), default="mock")
    parser.add_argument("--stt-model-path", type=Path, default=None)
    parser.add_argument("--stt-language", type=str, default=None)
    parser.add_argument("--stt-use-vad", action="store_true")
    parser.add_argument("--mic-duration", type=float, default=4.0)
    parser.add_argument("--mic-device", type=str, default=None)
    parser.add_argument("--mic-rate", type=int, default=16_000)
    parser.add_argument("--mic-channels", type=int, default=1)
    parser.add_argument("--mic-format", type=str, default="S16_LE")
    parser.add_argument("--mic-arecord-bin", type=Path, default=Path("/usr/bin/arecord"))
    parser.add_argument("--mic-output-dir", type=Path, default=None)

    parser.add_argument("--disable-tts", action="store_true")
    parser.add_argument("--tts-backend", choices=("piper", "stdout"), default=None)
    parser.add_argument("--tts-voice", type=str, default="amy-low")
    parser.add_argument("--tts-model-path", type=Path, default=None)
    parser.add_argument("--tts-piper-bin", type=Path, default=None)
    parser.add_argument("--tts-playback-bin", type=Path, default=Path("/usr/bin/aplay"))
    parser.add_argument("--tts-speaker-device", type=str, default=None)

    parser.add_argument("--vlm-hef-path", type=Path, default=None)
    parser.add_argument("--vlm-hef-dir", type=Path, default=None)
    parser.add_argument("--qa-profile", type=str, default="latency")
    parser.add_argument("--question-prefix", type=str, default="User question (from speech):")
    parser.add_argument(
        "--prompt-template",
        type=str,
        default="Answer the user's visual question using the image only. Be concise, factual, and avoid meta-commentary.",
    )
    parser.add_argument("--vizcap-fallback-mode", choices=("safe", "aggressive", "none"), default="safe")
    parser.add_argument("--vizcap-use-yolo", action="store_true")
    parser.add_argument("--vizcap-no-yolo", action="store_true")
    parser.add_argument("--vizcap-use-ocr", action="store_true")
    parser.add_argument(
        "--no-preload-models",
        action="store_true",
        help="disable startup model preload pass",
    )
    parser.add_argument(
        "--no-autowarm",
        action="store_true",
        help="disable startup warmup pass",
    )
    parser.add_argument(
        "--startup-no-fail-fast",
        action="store_true",
        help="continue serving even if startup preload/warmup reports errors",
    )
    parser.add_argument(
        "--shutdown-drain-timeout",
        type=float,
        default=3.0,
        help="seconds to drain pending TTS output on shutdown (0 means wait indefinitely)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Privasee app runtime")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    ui = subparsers.add_parser("ui", help="run local web UI")
    _add_common_args(ui)
    ui.add_argument("--host", type=str, default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8000)

    headless = subparsers.add_parser("headless", help="run terminal headless mode")
    _add_common_args(headless)
    headless.add_argument(
        "--once", action="store_true", help="run once immediately, with no keyboard input"
    )
    headless.add_argument(
        "--max-cycles", type=int, default=0, help="stop after N triggered cycles (0 = unlimited)"
    )

    return parser


def build_config(args: argparse.Namespace) -> AppConfig:
    cfg = AppConfig()
    cfg.vlm.mode = args.runtime_mode

    cfg.image.source = args.image_source
    cfg.image.manual_image_path = args.manual_image_path
    if args.demo_images_dir is not None:
        cfg.image.demo_images_dir = args.demo_images_dir
    cfg.image.demo_seed = args.demo_seed
    cfg.image.smart_camera_source = parse_camera_source(args.smart_camera_source)
    cfg.image.smart_camera_type = args.smart_camera_type
    cfg.image.smart_camera_width = int(args.smart_camera_width)
    cfg.image.smart_camera_height = int(args.smart_camera_height)

    cfg.audio.stt_backend = args.stt_backend
    if args.stt_model_path is not None:
        cfg.audio.stt_model_path = args.stt_model_path
    cfg.audio.stt_language = args.stt_language
    cfg.audio.stt_use_vad = bool(args.stt_use_vad)
    cfg.audio.mic_duration_s = float(args.mic_duration)
    cfg.audio.mic_device = args.mic_device
    cfg.audio.mic_rate_hz = int(args.mic_rate)
    cfg.audio.mic_channels = int(args.mic_channels)
    cfg.audio.mic_format = args.mic_format
    cfg.audio.mic_arecord_bin = args.mic_arecord_bin
    if args.mic_output_dir is not None:
        cfg.audio.mic_output_dir = args.mic_output_dir

    cfg.tts.enabled = not bool(args.disable_tts)
    cfg.tts.backend = args.tts_backend or ("stdout" if args.runtime_mode == "simulate" else "piper")
    cfg.tts.voice = args.tts_voice
    cfg.tts.model_path = args.tts_model_path
    cfg.tts.piper_binary = args.tts_piper_bin
    cfg.tts.playback_binary = args.tts_playback_bin
    cfg.tts.speaker_device = args.tts_speaker_device

    if args.vlm_hef_path is not None:
        cfg.vlm.vlm_hef_path = args.vlm_hef_path
    if args.vlm_hef_dir is not None:
        cfg.vlm.hef_dir = args.vlm_hef_dir
    cfg.vlm.qa_profile = args.qa_profile
    cfg.vlm.question_prefix = args.question_prefix
    cfg.vlm.base_prompt_template = args.prompt_template
    cfg.vlm.vizcap_fallback_mode = str(args.vizcap_fallback_mode)
    cfg.vlm.vizcap_use_yolo = bool(args.vizcap_use_yolo) and not bool(args.vizcap_no_yolo)
    cfg.vlm.vizcap_use_ocr = bool(args.vizcap_use_ocr)
    cfg.runtime.preload_models = not bool(args.no_preload_models)
    cfg.runtime.autowarm = not bool(args.no_autowarm)
    cfg.runtime.fail_fast_on_startup_error = not bool(args.startup_no_fail_fast)
    cfg.runtime.shutdown_drain_timeout_s = float(args.shutdown_drain_timeout)

    if hasattr(args, "host"):
        cfg.web.host = args.host
    if hasattr(args, "port"):
        cfg.web.port = int(args.port)
    if hasattr(args, "max_cycles"):
        cfg.headless.max_cycles = int(args.max_cycles)
        cfg.headless.once = args.once

    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = build_config(args)

    if args.subcommand == "ui":
        return run_ui_server(cfg)
    if args.subcommand == "headless":
        return run_headless(cfg)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
