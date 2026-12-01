from typing import Any

import pytest
from transformers import TrainerControl, TrainerState, TrainingArguments

from tunehive.core.training.callback import (
    EventCallback,
    ProgressThrottle,
    RunContext,
    finite_or_none,
)
from tunehive.protocol.events import Event, TrainingProgress


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_throttle_allows_one_event_per_interval() -> None:
    clock = FakeClock()
    throttle = ProgressThrottle(5.0, clock)
    assert throttle.ready()
    throttle.mark()
    clock.now = 4.9
    assert not throttle.ready()
    clock.now = 5.0
    assert throttle.ready()


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1.5, 1.5), ("2", 2.0), (float("nan"), None), (float("inf"), None), (None, None)],
)
def test_finite_or_none(value: Any, expected: float | None) -> None:
    assert finite_or_none(value) == expected


def make_callback(
    clock: FakeClock, cancel: bool = False, total: int = 10
) -> tuple[EventCallback, list[Event]]:
    sent: list[Event] = []
    callback = EventCallback(
        RunContext("u_1", "asst", "run1"),
        sent.append,
        total_steps=total,
        throttle=ProgressThrottle(5.0, clock),
        cancel_requested=lambda: cancel,
        clock=clock,
    )
    return callback, sent


def step(callback: EventCallback, global_step: int, loss: float) -> TrainerControl:
    args = TrainingArguments(output_dir="unused", report_to="none", use_cpu=True)
    state = TrainerState()
    state.global_step = global_step
    state.epoch = global_step / 10
    control = TrainerControl()
    callback.on_step_end(args, state, control)
    callback.on_log(args, state, control, logs={"loss": loss, "learning_rate": 1e-4})
    return control


def test_progress_is_throttled_but_last_step_and_flush_are_sent() -> None:
    clock = FakeClock()
    callback, sent = make_callback(clock)
    callback.on_train_begin(None, None, None)  # type: ignore[arg-type]
    for i in range(1, 10):
        clock.now = i * 1.0
        step(callback, i, loss=2.0 - i / 10)
    # Sent at t=1 and t=6 only.
    assert [e.payload.step for e in sent if isinstance(e, TrainingProgress)] == [1, 6]

    clock.now = 10.0
    step(callback, 10, loss=1.0)  # final step is always sent
    assert isinstance(sent[-1], TrainingProgress)
    assert sent[-1].payload.step == 10
    assert sent[-1].payload.eta_seconds == 0

    callback.flush()  # nothing new to send
    assert len(sent) == 3


def test_flush_sends_unsent_progress() -> None:
    clock = FakeClock()
    callback, sent = make_callback(clock)
    callback.on_train_begin(None, None, None)  # type: ignore[arg-type]
    step(callback, 1, loss=2.0)
    step(callback, 2, loss=1.5)
    callback.flush()
    last = sent[-1]
    assert isinstance(last, TrainingProgress)
    assert (last.payload.step, last.payload.loss) == (2, 1.5)


def test_nan_loss_is_sent_as_none() -> None:
    callback, sent = make_callback(FakeClock())
    step(callback, 1, loss=float("nan"))
    assert isinstance(sent[0], TrainingProgress)
    assert sent[0].payload.loss is None


def test_cancel_request_stops_training() -> None:
    callback, _ = make_callback(FakeClock(), cancel=True)
    control = step(callback, 3, loss=1.0)
    assert control.should_training_stop
    assert callback.cancelled
