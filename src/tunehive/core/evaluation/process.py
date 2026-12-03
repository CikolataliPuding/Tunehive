"""Runs evaluation in a separate process, like training.

Generating answers loads the base model and adapters; an OOM or CUDA error there must
not take down Studio. The parent writes an :class:`EvaluationJob` into the job folder
(the run's folder, or ``documents_eval/`` for a base model evaluated with documents
only), the child (``worker.py``) evaluates and writes ``eval_report.json`` next to it.
"""

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tunehive.core.assistants.project import Project
from tunehive.core.assistants.versions import documents_eval_dir
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.fileio import write_model_json
from tunehive.core.jobs.child import JobResult
from tunehive.core.jobs.process import JobProcess
from tunehive.core.models.sources import ModelRef
from tunehive.protocol.events import Event

JOB_FILE = "eval_job.json"
CANCEL_FILE = "CANCEL_EVAL"
LOG_FILE = "eval.log"
WORKER_MODULE = "tunehive.core.evaluation.worker"


class EvaluationJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    project_root: Path
    assistant_id: str
    run_id: str | None = None
    """The run to evaluate; or None with ``base_model`` for a documents-only evaluation."""
    base_model: ModelRef | None = None
    """A base model to evaluate with the assistant's documents, without training."""
    device: str = "auto"
    """Device for a documents-only evaluation (a run uses the device it trained on)."""
    eval_set_path: Path
    actor: str
    settings: GenerationSettings = Field(default_factory=GenerationSettings)

    @model_validator(mode="after")
    def _one_subject(self) -> Self:
        if (self.run_id is None) == (self.base_model is None):
            raise ValueError("evaluate either a run or a base model")
        return self

    def folder(self, project: Project) -> Path:
        """Where the job's files and report go."""
        if self.run_id is not None:
            return project.runs_dir(self.assistant_id) / self.run_id
        return documents_eval_dir(project, self.assistant_id)


class EvaluationProcess:
    def __init__(
        self,
        job: EvaluationJob,
        on_event: Callable[[Event], None],
        on_log: Callable[[str], None] | None = None,
        python: str = sys.executable,
    ) -> None:
        self.job = job
        self.job_dir = job.folder(Project.open(job.project_root))
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self._job = JobProcess(
            WORKER_MODULE,
            job_file=self.job_dir / JOB_FILE,
            cancel_file=self.job_dir / CANCEL_FILE,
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
        write_model_json(self.job_dir / JOB_FILE, self.job)
        self._job.start()

    def cancel(self, grace_seconds: float = 30.0) -> None:
        self._job.cancel(grace_seconds)

    def kill(self) -> None:
        self._job.kill()

    def wait(self, timeout: float | None = None) -> JobResult:
        return self._job.wait(timeout)
