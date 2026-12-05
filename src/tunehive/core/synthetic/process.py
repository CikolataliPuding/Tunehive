"""Runs question generation in a separate process, like training and evaluation.

The parent writes a :class:`QuestionJob` into the generation's folder; the child
(``worker.py``) loads the model, writes the pairs next to it and reports progress on
stderr as ``PROGRESS_PREFIX`` lines (kept, wanted, passages asked, passages available).
"""

import sys
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from tunehive.core.assistants.project import Project
from tunehive.core.fileio import write_model_json
from tunehive.core.jobs.child import JobResult
from tunehive.core.jobs.process import JobProcess
from tunehive.core.models.sources import ModelRef
from tunehive.core.synthetic.questions import QuestionSettings
from tunehive.core.synthetic.run import questions_dir
from tunehive.protocol.events import Event

JOB_FILE = "questions_job.json"
CANCEL_FILE = "CANCEL_QUESTIONS"
LOG_FILE = "questions.log"
WORKER_MODULE = "tunehive.core.synthetic.worker"
PROGRESS_PREFIX = "@@tunehive-progress "


class QuestionJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    project_root: Path
    assistant_id: str
    generation_id: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")
    model: ModelRef
    device: str = "auto"
    actor: str
    settings: QuestionSettings = Field(default_factory=QuestionSettings)

    def folder(self, project: Project) -> Path:
        return questions_dir(project, self.assistant_id) / self.generation_id


def parse_progress(line: str) -> tuple[int, int, int, int] | None:
    """``(kept, wanted, asked, available)`` from a progress line, else None."""
    if not line.startswith(PROGRESS_PREFIX):
        return None
    try:
        kept, wanted, asked, available = (int(p) for p in line[len(PROGRESS_PREFIX) :].split())
    except ValueError:
        return None
    return kept, wanted, asked, available


class QuestionProcess:
    def __init__(
        self,
        job: QuestionJob,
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
