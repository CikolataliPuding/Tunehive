"""Runs evaluation in a separate process, like training.

Generating answers loads the base model and adapters; an OOM or CUDA error there must
not take down Studio. The parent writes an :class:`EvaluationJob` into the run folder,
the child (``worker.py``) evaluates and writes ``eval_report.json`` next to it.
"""

import sys
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from tunehive.core.assistants.project import Project
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.fileio import write_model_json
from tunehive.core.jobs.child import JobResult
from tunehive.core.jobs.process import JobProcess
from tunehive.protocol.events import Event

JOB_FILE = "eval_job.json"
CANCEL_FILE = "CANCEL_EVAL"
LOG_FILE = "eval.log"
WORKER_MODULE = "tunehive.core.evaluation.worker"


class EvaluationJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    project_root: Path
    assistant_id: str
    run_id: str
    eval_set_path: Path
    actor: str
    settings: GenerationSettings = Field(default_factory=GenerationSettings)


class EvaluationProcess:
    def __init__(
        self,
        job: EvaluationJob,
        on_event: Callable[[Event], None],
        on_log: Callable[[str], None] | None = None,
        python: str = sys.executable,
    ) -> None:
        self.job = job
        self.run_dir = Project.open(job.project_root).runs_dir(job.assistant_id) / job.run_id
        self._job = JobProcess(
            WORKER_MODULE,
            job_file=self.run_dir / JOB_FILE,
            cancel_file=self.run_dir / CANCEL_FILE,
            on_event=on_event,
            on_log=on_log,
            python=python,
        )

    @property
    def cancel_requested(self) -> bool:
        return self._job.cancel_requested

    @property
    def running(self) -> bool:
        return self._job.running

    def start(self) -> None:
        write_model_json(self.run_dir / JOB_FILE, self.job)
        self._job.start()

    def cancel(self, grace_seconds: float = 30.0) -> None:
        self._job.cancel(grace_seconds)

    def kill(self) -> None:
        self._job.kill()

    def wait(self, timeout: float | None = None) -> JobResult:
        return self._job.wait(timeout)
