"""The parent side of a job subprocess.

A crash, OOM or CUDA error in a job kills only the child process. If the child
exits without reporting a result, :meth:`JobProcess.wait` makes one up: cancelled if
the user asked to cancel, otherwise failed with ``job.process_crashed``.
Callbacks run on reader threads; a UI must hand them over to its own thread.
"""

import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from tunehive.core.jobs.child import EVENT_PREFIX, PROCESS_CRASHED, RESULT_PREFIX, JobResult
from tunehive.protocol.events import Event, parse_event


class JobProcess:
    def __init__(
        self,
        worker_module: str,
        job_file: Path,
        cancel_file: Path,
        on_event: Callable[[Event], None],
        on_log: Callable[[str], None] | None = None,
        python: str = sys.executable,
    ) -> None:
        self._worker_module = worker_module
        self._job_file = job_file
        self._cancel_file = cancel_file
        self._on_event = on_event
        self._on_log = on_log or (lambda line: None)
        self._python = python
        self._proc: subprocess.Popen[str] | None = None
        self._readers: list[threading.Thread] = []
        self._cancel_requested = False
        self._kill_timer: threading.Timer | None = None
        self._reported: JobResult | None = None
        self._result: JobResult | None = None
        self.returncode: int | None = None

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        if self._proc is not None:
            raise RuntimeError("job already started")
        self._cancel_file.unlink(missing_ok=True)
        env = os.environ.copy()
        env.update(
            PYTHONUTF8="1",
            PYTHONIOENCODING="utf-8",
            PYTHONUNBUFFERED="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            HF_HUB_DISABLE_PROGRESS_BARS="1",
            TOKENIZERS_PARALLELISM="false",
        )
        platform_kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            # Keep Ctrl+C in the console from killing the job; the parent cancels instead.
            platform_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            platform_kwargs["start_new_session"] = True

        self._proc = subprocess.Popen(
            [
                self._python,
                "-m",
                self._worker_module,
                "--job",
                str(self._job_file),
                "--cancel-file",
                str(self._cancel_file),
            ],
            stdin=subprocess.DEVNULL,  # see child.py: stdin pipes can deadlock on Windows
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
            threading.Thread(target=self._read_stdout, args=(self._proc.stdout,), daemon=True),
            threading.Thread(target=self._read_stderr, args=(self._proc.stderr,), daemon=True),
        ]
        for reader in self._readers:
            reader.start()

    def cancel(self, grace_seconds: float = 30.0) -> None:
        """Ask the job to stop at its next check; kill it if it has not stopped in time."""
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

    def wait(self, timeout: float | None = None) -> JobResult:
        """Wait for the job to end; raises ``subprocess.TimeoutExpired`` on timeout."""
        if self._proc is None:
            raise RuntimeError("job not started")
        returncode = self._proc.wait(timeout)
        if self._result is None:
            for reader in self._readers:
                reader.join()
            if self._kill_timer is not None:
                self._kill_timer.cancel()
            self._cancel_file.unlink(missing_ok=True)
            self.returncode = returncode
            self._result = self._reported or self._made_up_result(returncode)
        return self._result

    def _made_up_result(self, returncode: int) -> JobResult:
        if self._cancel_requested:
            return JobResult(status="cancelled")
        self._on_log(f"job exited with code {returncode} without reporting a result")
        return JobResult(status="failed", error_code=PROCESS_CRASHED)

    def _read_stdout(self, stream: Any) -> None:
        for raw in stream:
            line = raw.rstrip("\r\n")
            try:
                if line.startswith(EVENT_PREFIX):
                    self._on_event(parse_event(line[len(EVENT_PREFIX) :]))
                elif line.startswith(RESULT_PREFIX):
                    self._reported = JobResult.model_validate_json(line[len(RESULT_PREFIX) :])
                elif line:
                    self._on_log(line)
            except ValidationError as exc:
                self._on_log(f"ignored an invalid line from the job: {exc}")

    def _read_stderr(self, stream: Any) -> None:
        for raw in stream:
            self._on_log(raw.rstrip("\r\n"))
