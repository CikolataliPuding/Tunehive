"""Runs training in a separate process and turns its output into events.

A crash, OOM or CUDA error in training kills only the child process. If the child
dies without reporting a final event, the parent reports one on its behalf.
Callbacks are invoked from reader threads; a UI must hand them over to its own thread.
"""

import os
import subprocess
import sys
import threading
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from tunehive.core.training.callback import RunIds
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.worker import EVENT_PREFIX
from tunehive.protocol.events import (
    Event,
    TrainingCancelled,
    TrainingCancelledPayload,
    TrainingFailed,
    TrainingFailedPayload,
    TrainingProgress,
    parse_event,
)

CONFIG_FILE = "config.json"
CANCEL_FILE = "CANCEL"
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
        self._python = python
        self._proc: subprocess.Popen[str] | None = None
        self._readers: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._terminal_seen = False
        self._last_step = 0
        self._cancel_requested = False
        self._kill_timer: threading.Timer | None = None
        self._finalized = False
        self._cancel_file = config.output_dir / CANCEL_FILE

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        if self._proc is not None:
            raise RuntimeError("training process already started")
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        config_path = self.config.output_dir / CONFIG_FILE
        config_path.write_text(self.config.model_dump_json(indent=2), encoding="utf-8")
        self._cancel_file.unlink(missing_ok=True)

        env = os.environ.copy()
        env.update(
            PYTHONUTF8="1",
            PYTHONIOENCODING="utf-8",
            PYTHONUNBUFFERED="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
        )
        platform_kwargs: dict[str, Any] = {}
        if os.name == "nt":
            # Keep Ctrl+C in the console from killing training; the parent cancels instead.
            platform_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            platform_kwargs["start_new_session"] = True

        self._proc = subprocess.Popen(
            [
                self._python,
                "-m",
                "tunehive.core.training.worker",
                "--config",
                str(config_path),
                "--cancel-file",
                str(self._cancel_file),
            ],
            # No stdin pipe: on Windows a pending read on it can deadlock the child.
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            **platform_kwargs,
        )
        assert self._proc.stdout is not None and self._proc.stderr is not None
        self._readers = [
            threading.Thread(target=self._read_events, args=(self._proc.stdout,), daemon=True),
            threading.Thread(target=self._read_logs, args=(self._proc.stderr,), daemon=True),
        ]
        for reader in self._readers:
            reader.start()

    def cancel(self, grace_seconds: float = 30.0) -> None:
        """Ask training to stop at the next step; kill it if it has not stopped in time."""
        if self._proc is None or self._cancel_requested:
            return
        self._cancel_requested = True
        self._cancel_file.touch()
        self._kill_timer = threading.Timer(grace_seconds, self.kill)
        self._kill_timer.daemon = True
        self._kill_timer.start()

    def kill(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()

    def wait(self, timeout: float | None = None) -> int:
        """Wait for the process; raises ``subprocess.TimeoutExpired`` on timeout."""
        if self._proc is None:
            raise RuntimeError("training process not started")
        returncode = self._proc.wait(timeout)
        self._finalize(returncode)
        return returncode

    def _finalize(self, returncode: int) -> None:
        if self._finalized:
            return
        self._finalized = True
        for reader in self._readers:
            reader.join()
        if self._kill_timer is not None:
            self._kill_timer.cancel()
        self._cancel_file.unlink(missing_ok=True)
        if self._terminal_seen:
            return
        ids: RunIds = {
            "actor": self.config.actor,
            "assistant_id": self.config.assistant_id,
            "run_id": self.config.run_id,
        }
        event: Event
        if self._cancel_requested:
            event = TrainingCancelled(**ids, payload=TrainingCancelledPayload(step=self._last_step))
        else:
            self._on_log(f"training process exited with code {returncode} without a final event")
            event = TrainingFailed(
                **ids,
                payload=TrainingFailedPayload(
                    error_code="training.process_crashed", step=self._last_step
                ),
            )
        self._on_event(event)

    def _read_events(self, stream: Any) -> None:
        for raw in stream:
            line = raw.rstrip("\r\n")
            if not line.startswith(EVENT_PREFIX):
                if line:
                    self._on_log(line)
                continue
            try:
                event = parse_event(line[len(EVENT_PREFIX) :])
            except ValidationError as exc:
                self._on_log(f"ignored invalid event from training process: {exc}")
                continue
            with self._lock:
                if event.type in _TERMINAL_TYPES:
                    self._terminal_seen = True
                if isinstance(event, TrainingProgress):
                    self._last_step = event.payload.step
            self._on_event(event)

    def _read_logs(self, stream: Any) -> None:
        for raw in stream:
            self._on_log(raw.rstrip("\r\n"))
