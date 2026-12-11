"""
Vision Assist main entrypoint.

Runs the continuous camera loop and voice commands on a Pi or in simulation.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ORCHESTRATION_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ORCHESTRATION_ROOT.parent
VISION_ROOT = PROJECT_ROOT / "vision"
if str(ORCHESTRATION_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCHESTRATION_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio.mic_input import MicCaptureConfig, capture_wav_from_mic, list_audio_devices
from audio.tts_output import TTSOutput

from pipeline.fast_path import FastPath, FastPathConfig
from pipeline.intent_parser import Intent, ParsedIntent
from pipeline.safety_arbiter import SafetyArbiter
from pipeline.smart_path import SmartPath, SmartPathConfig
from pipeline.voice_interface import VoiceInterface
from stt.factory import create_stt_engine, supported_backends
from stt.types import STTEngineConfig
from stt.vizcap_bridge import VizCapBridge, VizCapBridgeConfig

# --- Paths ---
HEF_DIR = VISION_ROOT / "models" / "hef"
FACES_DIR = VISION_ROOT / "models" / "faces"
CHECKPOINT_FILE = VISION_ROOT / "checkpoints" / "milestones.jsonl"

REQUIRED_HEFS = {
    "fast_detect": "yolov11n.hef",
    "depth": "scdepthv3.hef",
    "face": "arcface_mobilefacenet.hef",
}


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


def ensure_layout() -> None:
    HEF_DIR.mkdir(parents=True, exist_ok=True)
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)


def missing_hef_paths(required_hefs: dict[str, str]) -> list[Path]:
    missing: list[Path] = []
    for filename in required_hefs.values():
        path = HEF_DIR / filename
        if not path.exists():
            missing.append(path)
    return missing


def append_checkpoint(event: str, **fields: Any) -> None:
    payload: dict[str, Any] = {
        "ts": datetime.now(UTC).isoformat(),
        "event": event,
    }
    payload.update(fields)
    with CHECKPOINT_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, separators=(",", ":")) + "\n")


def parse_camera_source(raw: str) -> int | str:
    value = raw.strip()
    if value.lower() == "rpi":
        return "rpi"
    try:
        return int(value)
    except ValueError:
        return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Vision Assist runtime")
    parser.add_argument(
        "--mode",
        choices=("simulate", "hardware"),
        default="simulate",
        help="simulate: runnable without camera/NPU models; hardware: requires HEF assets",
    )
    parser.add_argument("--loop-hz", type=float, default=15.0, help="fast-path loop frequency")
    parser.add_argument(
        "--camera-source",
        default="0",
        help="camera source index/path; use 'rpi' for Picamera2 source",
    )
    parser.add_argument(
        "--camera-type",
        choices=("auto", "usb", "rpi"),
        default="auto",
        help="camera backend selection",
    )
    parser.add_argument("--camera-width", type=int, default=640, help="camera frame width")
    parser.add_argument("--camera-height", type=int, default=640, help="camera frame height")
    parser.add_argument(
        "--smart-only",
        action="store_true",
        help="run only smart-path commands (skip fast-path camera loop)",
    )
    parser.add_argument(
        "--smart-media",
        default="",
        help="optional image/video path for smart-path commands",
    )
    parser.add_argument(
        "--smart-camera",
        action="store_true",
        help="capture frames from camera and feed them into smart-path commands",
    )
    parser.add_argument(
        "--smart-camera-source",
        default="rpi",
        help="smart camera source index/path; use 'rpi' for Picamera2 camera module",
    )
    parser.add_argument(
        "--smart-camera-type",
        choices=("auto", "usb", "rpi"),
        default="auto",
        help="smart camera backend selection",
    )
    parser.add_argument("--smart-camera-width", type=int, default=640, help="smart camera frame width")
    parser.add_argument("--smart-camera-height", type=int, default=640, help="smart camera frame height")
    parser.add_argument(
        "--smart-camera-refresh-per-command",
        action="store_true",
        help="capture a fresh smart-camera frame before each dispatched command",
    )
    parser.add_argument(
        "--smart-frame-step",
        type=int,
        default=10,
        help="for video smart-media, read every Nth frame per command",
    )
    parser.add_argument(
        "--no-smart-loop-video",
        action="store_true",
        help="do not loop smart-media video when it reaches the end",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="optional runtime duration in seconds (0 means run until Ctrl+C)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="read command transcripts from stdin and dispatch intents",
    )
    parser.add_argument(
        "--require-wake-word",
        action="store_true",
        help="require wake word in transcripts before dispatch",
    )
    parser.add_argument(
        "--command",
        action="append",
        default=[],
        help="one-shot command transcript(s), can be repeated",
    )
    parser.add_argument(
        "--tts-backend",
        choices=("piper", "stdout"),
        default=None,
        help="TTS backend (stdout in simulation, Piper on device)",
    )
    parser.add_argument(
        "--tts-voice",
        type=str,
        default="amy-low",
        help="TTS voice preset (default: amy-low)",
    )
    parser.add_argument(
        "--tts-model-path",
        type=Path,
        default=None,
        help="optional explicit Piper ONNX model path",
    )
    parser.add_argument(
        "--tts-piper-bin",
        type=Path,
        default=None,
        help="piper executable path",
    )
    parser.add_argument(
        "--tts-playback-bin",
        type=Path,
        default=Path("/usr/bin/aplay"),
        help="audio playback binary for Piper wave output",
    )
    parser.add_argument(
        "--tts-speaker-device",
        type=str,
        default=None,
        help="optional ALSA playback device (for example: plughw:0,0)",
    )
    parser.add_argument(
        "--audio-list-devices",
        action="store_true",
        help="print ALSA playback/capture devices and exit",
    )
    parser.add_argument(
        "--stt-backend",
        choices=("none", *supported_backends()),
        default="none",
        help="STT backend for startup audio transcription batch",
    )
    parser.add_argument(
        "--stt-audio",
        action="append",
        default=[],
        help="audio file for STT (repeatable); typically 16 kHz mono wav",
    )
    parser.add_argument(
        "--stt-mic", action="store_true", help="record one mic clip and include it in STT batch"
    )
    parser.add_argument(
        "--stt-mic-duration",
        type=float,
        default=4.0,
        help="mic recording duration in seconds (rounded up for arecord)",
    )
    parser.add_argument(
        "--stt-mic-device",
        type=str,
        default=None,
        help="optional ALSA capture device (for example: plughw:1,0)",
    )
    parser.add_argument("--stt-mic-rate", type=int, default=16_000, help="mic capture sample rate")
    parser.add_argument("--stt-mic-channels", type=int, default=1, help="mic capture channels")
    parser.add_argument("--stt-mic-format", type=str, default="S16_LE", help="mic capture sample format")
    parser.add_argument(
        "--stt-mic-output",
        type=Path,
        default=None,
        help="optional output WAV path for mic recording",
    )
    parser.add_argument(
        "--stt-mic-arecord-bin",
        type=Path,
        default=Path("/usr/bin/arecord"),
        help="arecord executable path for mic capture",
    )
    parser.add_argument(
        "--stt-model-path",
        type=Path,
        default=default_parakeet_model_path(),
        help="local Parakeet ONNX model directory path",
    )
    parser.add_argument("--stt-language", type=str, default=None, help="optional STT language code")
    parser.add_argument(
        "--stt-use-vad", action="store_true", help="enable VAD for STT backend if supported"
    )
    parser.add_argument(
        "--stt-dispatch", action="store_true", help="dispatch STT transcripts to intent parser"
    )
    parser.add_argument("--stt-only", action="store_true", help="process STT batch and exit")
    parser.add_argument("--stt-photo", type=Path, default=None, help="photo path for STT -> VizCap flow")
    parser.add_argument(
        "--stt-vizcap",
        action="store_true",
        help="run VizCap caption after each STT transcript using --stt-photo",
    )
    parser.add_argument(
        "--stt-vizcap-hef",
        type=Path,
        default=HEF_DIR / "qwen2_vl_2b_instruct.hef",
        help="Qwen2-VL HEF for VizCap bridge",
    )
    parser.add_argument(
        "--stt-vizcap-template-file",
        type=Path,
        default=None,
        help="optional VizCap template file",
    )
    parser.add_argument(
        "--stt-vizcap-no-yolo", action="store_true", help="disable YOLO hints for VizCap"
    )
    parser.add_argument("--stt-vizcap-use-ocr", action="store_true", help="enable OCR hints for VizCap")
    return parser


def run(args: argparse.Namespace) -> int:
    ensure_layout()
    if args.audio_list_devices:
        device_info = list_audio_devices(
            playback_binary=args.tts_playback_bin, capture_binary=args.stt_mic_arecord_bin
        )
        print("[audio] playback devices")
        print(device_info["playback"] or "(none)")
        print("\n[audio] capture devices")
        print(device_info["capture"] or "(none)")
        return 0

    simulate = args.mode == "simulate"
    args.tts_backend = args.tts_backend or ("stdout" if simulate else "piper")
    camera_source = parse_camera_source(args.camera_source)
    smart_camera_source = parse_camera_source(args.smart_camera_source)
    smart_only = bool(args.smart_only)
    smart_media = Path(args.smart_media).expanduser().resolve() if args.smart_media else None
    if args.smart_camera and smart_media is not None:
        print("Cannot combine --smart-camera with --smart-media. Choose one smart-path input source.")
        return 1
    stt_audio_files = [Path(x).expanduser().resolve() for x in args.stt_audio]
    stt_photo = args.stt_photo.expanduser().resolve() if args.stt_photo is not None else None
    run_stt_vizcap = bool(args.stt_vizcap or stt_photo is not None)

    if run_stt_vizcap and stt_photo is None:
        print("STT->VizCap flow requires --stt-photo")
        return 1
    if stt_photo is not None and run_stt_vizcap and not stt_photo.exists():
        print(f"STT->VizCap image not found: {stt_photo}")
        return 1

    if not simulate and not smart_only:
        missing = missing_hef_paths(REQUIRED_HEFS)
        if missing:
            print("Missing required HEF files:")
            for path in missing:
                print(f"  {path}")
            print("\nDownload from: https://github.com/hailo-ai/hailo_model_zoo")
            print("See docs/hardware.md for details.")
            return 1

    tts = TTSOutput(
        backend=args.tts_backend,
        voice=args.tts_voice,
        model_path=args.tts_model_path,
        piper_binary=args.tts_piper_bin,
        playback_binary=args.tts_playback_bin,
        playback_device=args.tts_speaker_device,
    )
    stop_event = threading.Event()
    arbiter = SafetyArbiter(speak_fn=tts.speak)
    fast_path: FastPath | None = None
    if not smart_only:
        fast_path = FastPath(
            arbiter=arbiter,
            hef_dir=HEF_DIR,
            stop_event=stop_event,
            config=FastPathConfig(
                loop_hz=args.loop_hz,
                simulate=simulate,
                camera_source=camera_source,
                camera_source_type=args.camera_type,
                camera_width=args.camera_width,
                camera_height=args.camera_height,
            ),
        )

    smart_path = SmartPath(
        config=SmartPathConfig(
            simulate=simulate,
            hef_dir=HEF_DIR,
            faces_dir=FACES_DIR,
            media_path=smart_media,
            media_frame_step=args.smart_frame_step,
            loop_video=not args.no_smart_loop_video,
        )
    )

    smart_camera: Any | None = None
    if args.smart_camera:
        try:
            from pipeline.camera import CameraCapture
        except Exception as exc:
            print(f"Smart camera support unavailable: {exc}")
            return 1
        try:
            smart_camera = CameraCapture(
                source=smart_camera_source,
                width=args.smart_camera_width,
                height=args.smart_camera_height,
                source_type=args.smart_camera_type,
            )
        except Exception as exc:
            print(f"Failed to initialize smart camera source '{smart_camera_source}': {exc}")
            return 1

    def refresh_smart_camera_frame(*, reason: str) -> bool:
        if smart_camera is None:
            return False
        frame = smart_camera.read()
        if frame is None:
            print(f"[smart-camera][warn] failed to capture frame ({reason})")
            return False
        smart_path.ingest_frame(frame)
        return True

    if not simulate:
        missing_smart = smart_path.validate_assets()
        if missing_smart:
            print("Smart-path HEF files missing:")
            for path in missing_smart:
                print(f"  {path}")
            return 1

    def speak_and_print(text: str, priority: int) -> None:
        print(f"[response] {text}")
        tts.speak(text, priority=priority)

    def dispatch_intent(parsed: ParsedIntent) -> None:
        if args.smart_camera_refresh_per_command:
            refresh_smart_camera_frame(reason="command")
        if parsed.intent == Intent.DESCRIBE:
            speak_and_print(smart_path.describe_scene(), priority=1)
        elif parsed.intent == Intent.FIND:
            speak_and_print(smart_path.find_object(parsed.target), priority=1)
        elif parsed.intent == Intent.COUNT_PEOPLE:
            speak_and_print(smart_path.count_people(), priority=1)
        elif parsed.intent == Intent.PATH_CLEAR:
            speak_and_print(smart_path.is_path_clear(), priority=1)
        elif parsed.intent == Intent.READ:
            speak_and_print(smart_path.read_text(), priority=1)
        elif parsed.intent == Intent.WHO:
            speak_and_print(smart_path.identify_person(), priority=1)
        elif parsed.intent == Intent.STOP:
            tts.mute()
            speak_and_print("Alerts muted.", priority=0)
        elif parsed.intent == Intent.RESUME:
            tts.resume()
            speak_and_print("Alerts resumed.", priority=1)
        else:
            speak_and_print("Command not recognized.", priority=2)
        append_checkpoint("intent_dispatched", intent=parsed.intent, target=parsed.target)

    voice = VoiceInterface(
        dispatch_fn=dispatch_intent,
        require_wake_word=args.require_wake_word,
    )

    def run_stt_batch() -> int:
        if args.stt_mic:
            if args.stt_backend == "none":
                print("Mic capture requested but --stt-backend is 'none'.")
                return 1
            if args.stt_mic_duration <= 0:
                print("--stt-mic-duration must be > 0")
                return 1
            mic_output = (
                args.stt_mic_output.expanduser().resolve()
                if args.stt_mic_output is not None
                else (
                    PROJECT_ROOT
                    / "stt"
                    / "recordings"
                    / f"mic_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
                )
            )
            try:
                captured = capture_wav_from_mic(
                    MicCaptureConfig(
                        output_path=mic_output,
                        duration_s=float(args.stt_mic_duration),
                        sample_rate_hz=int(args.stt_mic_rate),
                        channels=int(args.stt_mic_channels),
                        sample_format=str(args.stt_mic_format),
                        capture_device=args.stt_mic_device,
                        arecord_binary=args.stt_mic_arecord_bin,
                    )
                )
            except Exception as exc:
                print(f"Failed to capture mic audio: {exc}")
                return 1
            print(f"[stt] captured mic audio: {captured}")
            stt_audio_files.append(captured)

        if not stt_audio_files:
            return 0
        if args.stt_backend == "none":
            print("STT audio was provided but --stt-backend is 'none'.")
            return 1

        try:
            stt_engine = create_stt_engine(
                STTEngineConfig(
                    backend=args.stt_backend,
                    model_path=args.stt_model_path,
                    language=args.stt_language,
                    use_vad=bool(args.stt_use_vad),
                )
            )
        except Exception as exc:
            print(f"Failed to initialize STT backend '{args.stt_backend}': {exc}")
            return 1
        vizcap: VizCapBridge | None = None
        if run_stt_vizcap and stt_photo is not None:
            try:
                vizcap = VizCapBridge(
                    VizCapBridgeConfig(
                        hef_path=args.stt_vizcap_hef,
                        fallback_mode="safe",
                        use_yolo=(not bool(args.stt_vizcap_no_yolo)),
                        use_ocr=bool(args.stt_vizcap_use_ocr),
                        template_file=args.stt_vizcap_template_file,
                    )
                )
            except Exception as exc:
                print(f"Failed to initialize VizCap bridge: {exc}")
                stt_engine.close()
                return 1

        try:
            for audio_path in stt_audio_files:
                result = stt_engine.transcribe_file(audio_path)
                print(
                    f"[stt:{result.backend}] {result.audio_path.name} "
                    f"({result.latency_ms:.1f} ms): {result.text}"
                )
                append_checkpoint(
                    "stt_transcript",
                    backend=result.backend,
                    audio_path=str(result.audio_path),
                    text=result.text,
                    latency_ms=round(result.latency_ms, 2),
                    segments=len(result.segments),
                )

                if args.stt_dispatch and result.text:
                    voice.handle_transcript(result.text)

                if vizcap is not None and stt_photo is not None:
                    caption_payload = vizcap.caption_image(stt_photo, transcript_hint=result.text)
                    speak_and_print(str(caption_payload["caption"]), priority=1)
                    append_checkpoint(
                        "stt_vizcap_caption",
                        image_path=str(stt_photo),
                        request_hint=caption_payload["request_hint"],
                        latency_ms=round(float(caption_payload["latency_ms"]), 2),
                    )
        finally:
            if vizcap is not None:
                vizcap.close()
            stt_engine.close()
        return 0

    def _handle_signal(_sig: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    append_checkpoint(
        "pipeline_start",
        mode=args.mode,
        loop_hz=args.loop_hz,
        smart_only=smart_only,
        smart_media=str(smart_media) if smart_media is not None else None,
        smart_camera=bool(args.smart_camera),
        smart_camera_source=str(smart_camera_source),
        smart_camera_type=args.smart_camera_type,
        smart_camera_width=args.smart_camera_width,
        smart_camera_height=args.smart_camera_height,
        smart_camera_refresh_per_command=bool(args.smart_camera_refresh_per_command),
        smart_frame_step=args.smart_frame_step,
        smart_loop_video=not args.no_smart_loop_video,
        camera_source=str(camera_source),
        camera_type=args.camera_type,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        interactive=bool(args.interactive),
        tts_backend=args.tts_backend,
        tts_voice=args.tts_voice,
        tts_model_path=str(args.tts_model_path) if args.tts_model_path is not None else None,
        tts_piper_bin=str(args.tts_piper_bin),
        tts_playback_bin=str(args.tts_playback_bin),
        tts_speaker_device=args.tts_speaker_device,
        stt_backend=args.stt_backend,
        stt_audio_count=(len(stt_audio_files) + (1 if args.stt_mic else 0)),
        stt_mic=bool(args.stt_mic),
        stt_mic_duration=args.stt_mic_duration,
        stt_mic_device=args.stt_mic_device,
        stt_mic_rate=args.stt_mic_rate,
        stt_mic_channels=args.stt_mic_channels,
        stt_mic_format=args.stt_mic_format,
        stt_mic_output=str(args.stt_mic_output) if args.stt_mic_output is not None else None,
        stt_only=bool(args.stt_only),
        stt_dispatch=bool(args.stt_dispatch),
        stt_photo=str(stt_photo) if stt_photo is not None else None,
        stt_vizcap=run_stt_vizcap,
    )
    if fast_path is not None:
        fast_path.start()
        print(f"Vision Assist started in {args.mode} mode. loop_hz={args.loop_hz:.1f}")
    else:
        print(f"Vision Assist started in {args.mode} smart-only mode.")

    if smart_camera is not None:
        if not refresh_smart_camera_frame(reason="startup"):
            print("[smart-camera][warn] failed to capture initial frame; continuing.")

    if stt_audio_files or args.stt_mic:
        stt_status = run_stt_batch()
        if stt_status != 0:
            return stt_status
        if args.stt_only:
            stop_event.set()

    for command in args.command:
        voice.handle_transcript(command)

    try:
        if args.interactive:
            print("Interactive command mode. Type 'exit' to stop.")
            while not stop_event.is_set():
                try:
                    line = input("> ").strip()
                except EOFError:
                    break
                if not line:
                    continue
                if line.lower() in ("exit", "quit"):
                    break
                voice.handle_transcript(line)
        elif args.duration > 0:
            deadline = time.monotonic() + args.duration
            while time.monotonic() < deadline and not stop_event.is_set():
                time.sleep(0.1)
        else:
            while not stop_event.is_set():
                time.sleep(0.25)
    finally:
        stop_event.set()
        if fast_path is not None:
            fast_path.join(timeout=2.0)
        if smart_camera is not None:
            close = getattr(smart_camera, "close", None)
            if callable(close):
                close()
        smart_path.close()
        tts.close()
        frames_processed = fast_path.frames_processed if fast_path is not None else 0
        avg_loop_ms = fast_path.average_loop_ms() if fast_path is not None else 0.0
        append_checkpoint(
            "pipeline_stop",
            frames_processed=frames_processed,
            avg_loop_ms=round(avg_loop_ms, 3),
        )
        print(f"Vision Assist stopped. frames={frames_processed}, avg_loop_ms={avg_loop_ms:.3f}")

    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
