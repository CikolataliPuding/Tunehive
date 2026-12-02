"""Runs an export in a separate process, like training and evaluation.

Merging loads a full 16-bit copy of the base model into memory; running out of memory
there must not take down Studio. The job files live in ``.tunehive/jobs/`` of the
project: versions are immutable, so nothing is written into their folders.
"""

import sys
import uuid
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from tunehive.core.export.export import ExportDtype, ExportFormat
from tunehive.core.fileio import write_model_json
from tunehive.core.jobs.child import JobResult
from tunehive.core.jobs.process import JobProcess
from tunehive.protocol.events import Event

JOBS_DIR = Path(".tunehive") / "jobs"
WORKER_MODULE = "tunehive.core.export.worker"


class ExportJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    project_root: Path
    assistant_id: str
    version_id: str
    out_dir: Path
    export_format: ExportFormat = "merged"
    dtype: ExportDtype = "bfloat16"
    actor: str


class ExportProcess:
    def __init__(
        self,
        job: ExportJob,
        on_log: Callable[[str], None] | None = None,
        on_event: Callable[[Event], None] | None = None,
        python: str = sys.executable,
    ) -> None:
        self.job = job
        self.job_dir = job.project_root / JOBS_DIR / f"export-{uuid.uuid4().hex[:12]}"
        self._job = JobProcess(
            WORKER_MODULE,
            job_file=self.job_dir / "job.json",
            cancel_file=self.job_dir / "CANCEL",
            on_event=on_event or (lambda event: None),
            on_log=on_log,
            python=python,
        )

    @property
    def log_file(self) -> Path:
        return self.job_dir / "export.log"

    @property
    def running(self) -> bool:
        return self._job.running

    def start(self) -> None:
        self.job_dir.mkdir(parents=True, exist_ok=True)
        write_model_json(self.job_dir / "job.json", self.job)
        self._job.start()

    def cancel(self, grace_seconds: float = 30.0) -> None:
        self._job.cancel(grace_seconds)

    def kill(self) -> None:
        self._job.kill()

    def wait(self, timeout: float | None = None) -> JobResult:
        return self._job.wait(timeout)
