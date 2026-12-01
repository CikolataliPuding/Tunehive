"""Runs training in a separate process and turns its output into events.

Built on :class:`tunehive.core.jobs.process.JobProcess`. If the child dies without a
final training event, the parent emits ``training.failed`` (or
``training.cancelled``) on its behalf, so every run ends with a terminal event.
Callbacks run on reader threads; a UI must hand them over to its own thread.
"""

import sys
from collections.abc import Callable

from tunehive.core.jobs.child import JobResult
from tunehive.core.jobs.process import JobProcess
from tunehive.core.training.callback import RunIds
from tunehive.core.training.config import TrainingConfig
from tunehive.protocol.events import (
    Event,
    TrainingCancelled,
    TrainingCancelledPayload,
    TrainingFailed,
    TrainingFailedPayload,
    TrainingProgress,
)

CONFIG_FILE = "config.json"
CANCEL_FILE = "CANCEL"
WORKER_MODULE = "tunehive.core.training.worker"
_TERMINAL_TYPES = frozenset({"training.finished", "training.failed", "training.cancelled"})


class TrainingProcess:
    def __init__(
        self,
        config: TrainingConfig,
        on_event: Callable[[Event], None],
        on_log: Callable[[str], None] | None = None,
        python: str = sys.executable,
    ) -> None:
        self.config = config
        self._on_event = on_event
        self._on_log = on_log or (lambda line: None)
        self._terminal_seen = False
        self._last_step = 0
        self._finalized = False
        self._job = JobProcess(
            WORKER_MODULE,
            job_file=config.output_dir / CONFIG_FILE,
            cancel_file=config.output_dir / CANCEL_FILE,
            on_event=self._handle_event,
            on_log=self._on_log,
            python=python,
        )
        self.result: JobResult | None = None

    @property
    def cancel_requested(self) -> bool:
        return self._job.cancel_requested

    @property
    def running(self) -> bool:
        return self._job.running

    def start(self) -> None:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        (self.config.output_dir / CONFIG_FILE).write_text(
            self.config.model_dump_json(indent=2), encoding="utf-8"
        )
        self._job.start()

    def cancel(self, grace_seconds: float = 30.0) -> None:
        """Ask training to stop at the next step; kill it if it has not stopped in time."""
        self._job.cancel(grace_seconds)

    def kill(self) -> None:
        self._job.kill()

    def wait(self, timeout: float | None = None) -> int:
        """Wait for the process and return its exit code.

        Raises ``subprocess.TimeoutExpired`` on timeout.
        """
        self.result = self._job.wait(timeout)
        if not self._finalized:
            self._finalized = True
            if not self._terminal_seen:
                self._on_event(self._made_up_event(self.result))
        assert self._job.returncode is not None
        return self._job.returncode

    def _made_up_event(self, result: JobResult) -> Event:
        ids: RunIds = {
            "actor": self.config.actor,
            "assistant_id": self.config.assistant_id,
            "run_id": self.config.run_id,
        }
        if result.status == "cancelled":
            return TrainingCancelled(**ids, payload=TrainingCancelledPayload(step=self._last_step))
        return TrainingFailed(
            **ids,
            payload=TrainingFailedPayload(
                error_code="training.process_crashed", step=self._last_step
            ),
        )

    def _handle_event(self, event: Event) -> None:
        if event.type in _TERMINAL_TYPES:
            self._terminal_seen = True
        if isinstance(event, TrainingProgress):
            self._last_step = event.payload.step
        self._on_event(event)
