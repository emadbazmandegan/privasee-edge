from __future__ import annotations

from apps.runtime.button_input import ButtonInputBackend, KeyboardEnterBackend
from apps.runtime.config import AppConfig
from apps.runtime.pipeline import PrivaseeCycleRunner


def _print_cycle_result(result) -> None:
    print("\n--- Cycle Result ---")
    print(f"success: {result.success}")
    if result.error:
        print(f"error: {result.error}")
    if result.image_name:
        print(f"image: {result.image_name}")
    if result.audio_path is not None and result.metadata.get("stt_backend") != "mock":
        print(f"audio: {result.audio_path}")
    if result.stt_text:
        print(f"stt: {result.stt_text}")
    if result.vlm_prompt:
        print(f"prompt: {result.vlm_prompt}")
    if result.vlm_answer:
        print(f"answer: {result.vlm_answer}")
    if result.latency_ms:
        print(f"latency_ms: {result.latency_ms}")


def run_headless(
    config: AppConfig,
    *,
    button_backend: ButtonInputBackend | None = None,
    runner: PrivaseeCycleRunner | None = None,
) -> int:
    backend = button_backend or KeyboardEnterBackend()
    owned_runner = runner is None
    cycle_runner = runner or PrivaseeCycleRunner(config)
    cycle_count = 0
    max_cycles = int(config.headless.max_cycles or 0)
    startup = getattr(cycle_runner, "startup_diagnostics", {"ok": True, "steps": {}, "errors": []})

    print("PrivaSee headless mode started.")
    if startup.get("ok", True):
        steps = ", ".join(sorted(startup.get("steps", {}).keys()))
        print(f"Startup preload/warmup complete ({steps}).")
    else:
        print(f"Startup reported errors: {startup.get('errors', [])}")
    immediate = config.headless.once or (
        config.vlm.mode == "simulate" and config.image.source == "demo" and max_cycles == 1
    )
    if config.vlm.mode == "simulate":
        print("Simulation • image statistics only • no model inference")
    if not immediate:
        print("Press Enter to trigger capture. Type q then Enter to stop.")

    try:
        if immediate:
            result = cycle_runner.run_cycle()
            _print_cycle_result(result)
            return 0 if result.success else 1
        while True:
            event = backend.wait_for_trigger()
            if event.should_stop:
                break
            if not event.triggered:
                continue
            result = cycle_runner.run_cycle()
            _print_cycle_result(result)
            cycle_count += 1
            if max_cycles > 0 and cycle_count >= max_cycles:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if owned_runner:
            cycle_runner.close()

    print("PrivaSee headless mode stopped.")
    return 0
