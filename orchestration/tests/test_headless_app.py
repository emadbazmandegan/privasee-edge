from __future__ import annotations

from apps.runtime.button_input import MockButtonBackend, TriggerEvent
from apps.runtime.config import AppConfig
from apps.runtime.headless_app import run_headless
from apps.runtime.runtime_types import PipelineResult


class _FakeRunner:
    def __init__(self) -> None:
        self.calls = 0
        self.closed = False

    def run_cycle(self, *, image_bytes=None, image_name=None) -> PipelineResult:
        _ = image_bytes, image_name
        self.calls += 1
        return PipelineResult(
            success=True,
            capture_source="demo-pool",
            image_name="demo.jpg",
            stt_text="where is the door",
            vlm_prompt="User question (from speech): where is the door",
            vlm_answer="Door is ahead.",
            latency_ms={"total_ms": 11.0},
        )

    def close(self) -> None:
        self.closed = True


def test_headless_runs_until_stop_event():
    cfg = AppConfig()
    events = [
        TriggerEvent(triggered=True, should_stop=False, source="mock"),
        TriggerEvent(triggered=False, should_stop=True, source="mock"),
    ]
    backend = MockButtonBackend(events)
    runner = _FakeRunner()

    rc = run_headless(cfg, button_backend=backend, runner=runner)
    assert rc == 0
    assert runner.calls == 1
    assert runner.closed is False
