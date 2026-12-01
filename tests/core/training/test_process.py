"""End-to-end: training in a real subprocess, events back over the stdout pipe."""

import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from tunehive.core.models.sources import ModelRef
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.process import TrainingProcess
from tunehive.protocol.events import (
    Event,
    TrainingCancelled,
    TrainingFailed,
    TrainingFinished,
    TrainingProgress,
)

MakeConfig = Callable[..., TrainingConfig]

pytestmark = pytest.mark.slow


def run(process: TrainingProcess) -> int:
    process.start()
    return process.wait(timeout=180)


def test_subprocess_run_reports_events(make_config: MakeConfig) -> None:
    events: list[Event] = []
    logs: list[str] = []
    config = make_config()

    returncode = run(TrainingProcess(config, events.append, logs.append))

    assert returncode == 0, "\n".join(logs[-30:])
    assert [e.type for e in events][:2] == ["dataset.loaded", "training.started"]
    assert isinstance(events[-1], TrainingFinished)


def test_known_error_is_reported_with_its_key(make_config: MakeConfig, tmp_path: Path) -> None:
    events: list[Event] = []
    config = make_config(model=ModelRef(source="local", ref=str(tmp_path / "missing")))

    returncode = run(TrainingProcess(config, events.append))

    assert returncode == 1
    assert isinstance(events[-1], TrainingFailed)
    assert events[-1].payload.error_code == "model.not_found"


def test_cancel_via_cancel_file(make_config: MakeConfig) -> None:
    events: list[Event] = []
    first_progress = threading.Event()

    def on_event(event: Event) -> None:
        events.append(event)
        if isinstance(event, TrainingProgress):
            first_progress.set()

    config = make_config(max_steps=5000)
    process = TrainingProcess(config, on_event)
    process.start()
    assert first_progress.wait(timeout=180)
    process.cancel(grace_seconds=60)

    assert process.wait(timeout=120) == 0
    assert isinstance(events[-1], TrainingCancelled)
    assert events[-1].payload.step < 5000


def test_crash_without_final_event_is_reported_by_parent(make_config: MakeConfig) -> None:
    events: list[Event] = []
    first_progress = threading.Event()

    def on_event(event: Event) -> None:
        events.append(event)
        if isinstance(event, TrainingProgress):
            first_progress.set()

    config = make_config(max_steps=5000)
    process = TrainingProcess(config, on_event)
    process.start()
    assert first_progress.wait(timeout=180)
    process.kill()  # simulates a hard crash (e.g. a CUDA driver error)

    assert process.wait(timeout=60) != 0
    assert isinstance(events[-1], TrainingFailed)
    assert events[-1].payload.error_code == "training.process_crashed"
    assert events[-1].payload.step is not None and events[-1].payload.step >= 1
