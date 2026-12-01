"""A run's history, rebuilt from its events: loss curves, progress and outcome.

Used for the live training view (events arrive one by one) and for finished runs,
including runs started from the command line (events come from the event log).
"""

from collections.abc import Iterable
from typing import Literal

from tunehive.protocol.events import (
    DatasetLoaded,
    DatasetLoadedPayload,
    EvaluationDone,
    Event,
    TrainingCancelled,
    TrainingFailed,
    TrainingFinished,
    TrainingProgress,
    TrainingProgressPayload,
    TrainingStarted,
    TrainingStartedPayload,
)

RunState = Literal["preparing", "running", "finished", "failed", "cancelled"]


class RunHistory:
    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.state: RunState = "preparing"
        self.dataset: DatasetLoadedPayload | None = None
        self.started: TrainingStartedPayload | None = None
        self.progress: TrainingProgressPayload | None = None
        self.train_loss: list[tuple[int, float]] = []
        self.validation_loss: list[tuple[int, float]] = []
        self.final_loss: float | None = None
        self.duration_seconds: float | None = None
        self.error_code: str | None = None

    @classmethod
    def from_events(cls, run_id: str, events: Iterable[Event]) -> "RunHistory":
        history = cls(run_id)
        for event in events:
            history.add(event)
        return history

    @property
    def total_steps(self) -> int | None:
        if self.progress is not None:
            return self.progress.total_steps
        return self.started.total_steps if self.started else None

    @property
    def fraction(self) -> float:
        """Progress between 0 and 1."""
        if self.state == "finished":
            return 1.0
        total = self.total_steps
        if not total or self.progress is None:
            return 0.0
        return min(1.0, self.progress.step / total)

    def add(self, event: Event) -> bool:
        """Apply one event. Returns False if it belongs to another run or is not relevant."""
        if event.run_id is not None and event.run_id != self.run_id:
            # dataset.loaded has no run_id; it always comes first for its run.
            return False
        match event:
            case DatasetLoaded(payload=p):
                self.dataset = p
            case TrainingStarted(payload=p):
                self.started = p
                self.state = "running"
            case TrainingProgress(payload=p):
                self.progress = p
                if p.loss is not None and (not self.train_loss or self.train_loss[-1][0] < p.step):
                    self.train_loss.append((p.step, p.loss))
            case EvaluationDone(payload=p) if "val_loss" in p.metrics:
                step = int(p.metrics.get("step", self.progress.step if self.progress else 0))
                self.validation_loss.append((step, p.metrics["val_loss"]))
            case TrainingFinished(payload=p):
                self.state = "finished"
                self.final_loss = p.final_loss
                self.duration_seconds = p.duration_seconds
            case TrainingFailed(payload=p):
                self.state = "failed"
                self.error_code = p.error_code
            case TrainingCancelled():
                self.state = "cancelled"
            case _:
                return False
        return True
