"""Trainer callback that turns training progress into protocol events."""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from tunehive.core.training.types import EventSink, RunIds
from tunehive.protocol.events import (
    EvaluationDone,
    EvaluationDonePayload,
    TrainingProgress,
    TrainingProgressPayload,
)

Clock = Callable[[], float]


@dataclass(frozen=True)
class RunContext:
    """Envelope IDs shared by every event of one run."""

    actor: str
    assistant_id: str
    run_id: str

    def ids(self) -> RunIds:
        return {"actor": self.actor, "assistant_id": self.assistant_id, "run_id": self.run_id}


_MAX_PERPLEXITY = 1e12


def validation_metrics(metrics: dict[str, Any], step: int) -> dict[str, float]:
    """Validation loss, perplexity and the training step they were measured at."""
    loss = finite_or_none(metrics.get("eval_loss"))
    if loss is None:
        return {}
    perplexity = min(math.exp(min(loss, 700)), _MAX_PERPLEXITY)
    return {"val_loss": loss, "perplexity": perplexity, "step": float(step)}


EARLY_STOP_MIN_GAIN = 1e-4
"""A validation loss must drop by more than this to count as an improvement."""


class ProgressThrottle:
    """Allows at most one event per ``interval_seconds``."""

    def __init__(self, interval_seconds: float, clock: Clock = time.monotonic) -> None:
        self._interval = interval_seconds
        self._clock = clock
        self._last: float | None = None

    def ready(self) -> bool:
        return self._last is None or self._clock() - self._last >= self._interval

    def mark(self) -> None:
        self._last = self._clock()


def finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class EventCallback(TrainerCallback):
    """Emits throttled ``training.progress`` events and handles cancel requests."""

    def __init__(
        self,
        context: RunContext,
        sink: EventSink,
        total_steps: int,
        throttle: ProgressThrottle,
        cancel_requested: Callable[[], bool],
        clock: Clock = time.monotonic,
        early_stopping_patience: int | None = None,
    ) -> None:
        self._context = context
        self._patience = early_stopping_patience
        self._best_validation: float | None = None
        self._passes_without_gain = 0
        self.stopped_early = False
        """The validation loss stopped improving, so training ended before the last step."""
        self._sink = sink
        self._total_steps = total_steps
        self._throttle = throttle
        self._cancel_requested = cancel_requested
        self._clock = clock
        self._started_at: float | None = None
        self._learning_rate: float | None = None
        self._epoch: float | None = None
        self._last_sent_step = -1
        self.step = 0
        self.last_loss: float | None = None
        self.cancelled = False
        self.last_validation: dict[str, float] = {}
        self.last_validation_step: int | None = None

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        self._started_at = self._clock()

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        self.step = state.global_step
        self._epoch = finite_or_none(state.epoch)
        if self._cancel_requested():
            self.cancelled = True
            control.should_training_stop = True

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs or "loss" not in logs:
            return  # e.g. the end-of-training summary
        self.step = state.global_step
        self.last_loss = finite_or_none(logs["loss"])
        self._learning_rate = finite_or_none(logs.get("learning_rate"))
        if self._throttle.ready() or self.step >= self._total_steps:
            self._emit()

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        values = validation_metrics(metrics or {}, state.global_step)
        if not values:
            return
        self.last_validation = values
        self.last_validation_step = state.global_step
        self._sink(
            EvaluationDone(**self._context.ids(), payload=EvaluationDonePayload(metrics=values))
        )
        self._check_early_stop(values["val_loss"], state, control)

    def _check_early_stop(self, loss: float, state: TrainerState, control: TrainerControl) -> None:
        if self._patience is None:
            return
        if self._best_validation is None or loss < self._best_validation - EARLY_STOP_MIN_GAIN:
            self._best_validation = loss
            self._passes_without_gain = 0
            return
        self._passes_without_gain += 1
        if self._passes_without_gain >= self._patience and state.global_step < self._total_steps:
            self.stopped_early = True
            control.should_training_stop = True

    def flush(self) -> None:
        """Send the latest progress if it has not been sent yet."""
        if self.step != self._last_sent_step:
            self._emit()

    def _emit(self) -> None:
        step = min(self.step, self._total_steps)
        learning_rate = self._learning_rate
        self._sink(
            TrainingProgress(
                **self._context.ids(),
                payload=TrainingProgressPayload(
                    step=step,
                    total_steps=self._total_steps,
                    loss=self.last_loss,
                    learning_rate=learning_rate if learning_rate and learning_rate >= 0 else None,
                    epoch=self._epoch,
                    eta_seconds=self._eta_seconds(step),
                ),
            )
        )
        self._last_sent_step = self.step
        self._throttle.mark()

    def _eta_seconds(self, step: int) -> float | None:
        if self._started_at is None or step <= 0:
            return None
        elapsed = self._clock() - self._started_at
        return max(0.0, elapsed / step * (self._total_steps - step))
