"""The child side of a job subprocess (training, evaluation).

Protocol with the parent (see ``process.py``):

* stdout carries only protocol lines, UTF-8, one per line:
  ``EVENT_PREFIX`` + a JSON event, and at the end ``RESULT_PREFIX`` + a JSON
  :class:`JobResult`. Anything libraries print to stdout (including C-level writes
  to fd 1) is redirected to stderr.
* stderr carries logs and tracebacks.
* Cancelling: the parent creates the cancel file; the job checks for it between
  steps and stops gracefully. Not stdin: on Windows a thread blocked reading a stdin
  pipe can deadlock other I/O in the process, so stdin is not used at all.
"""

import os
import sys
from typing import Literal, TextIO

from pydantic import BaseModel, ConfigDict

from tunehive.protocol.events import Event, dump_event

EVENT_PREFIX = "@@tunehive-event "
RESULT_PREFIX = "@@tunehive-result "
PROCESS_CRASHED = "job.process_crashed"
"""The error key when a job ends without reporting how it ended."""


class JobResult(BaseModel):
    """How a job ended. Local only: it never leaves the machine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["finished", "failed", "cancelled"]
    error_code: str | None = None
    """A message key from ``tunehive.core.errors`` when the job failed."""


class JobCancelledError(Exception):
    """Raised inside a job when the user asked to cancel it."""


class ChildChannel:
    """Writes protocol lines to the real stdout of the child process."""

    def __init__(self) -> None:
        self._out = _claim_stdout()

    def emit(self, event: Event) -> None:
        self._write(EVENT_PREFIX + dump_event(event))

    def finish(self, result: JobResult) -> None:
        self._write(RESULT_PREFIX + result.model_dump_json())

    def _write(self, line: str) -> None:
        self._out.write(line + "\n")
        self._out.flush()


def _claim_stdout() -> TextIO:
    """Keep the real stdout for protocol lines; send everything else to stderr."""
    sys.stdout.flush()
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return open(protocol_fd, "w", encoding="utf-8", newline="\n", buffering=1)
