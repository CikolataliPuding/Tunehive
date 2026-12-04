"""Trying a finished run: your own questions, answered by the base model and the trained
one side by side, right after training.

Generation runs in a subprocess, like evaluation, so running out of memory never takes
Studio down. The questions and answers stay in the run's folder (``try_answers.json``)
and never go into events.

    python -m tunehive.core.evaluation.trying --job try_job.json --cancel-file CANCEL_TRY
"""

import argparse
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.evalset import EvalItem
from tunehive.core.evaluation.generation import BASE, GenerationSettings, generate_answers
from tunehive.core.fileio import write_model_json
from tunehive.core.jobs.child import ChildChannel, JobCancelledError, JobResult
from tunehive.core.jobs.process import JobProcess
from tunehive.core.training.record import RunRecord, read_run_record
from tunehive.core.training.types import ADAPTER_DIR
from tunehive.protocol.events import Event

JOB_FILE = "try_job.json"
CANCEL_FILE = "CANCEL_TRY"
ANSWERS_FILE = "try_answers.json"
WORKER_MODULE = "tunehive.core.evaluation.trying"
TRAINED = "trained"
MAX_QUESTIONS = 20
EXIT_FAILED = 1


class TryJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_dir: Path
    questions: list[str] = Field(min_length=1, max_length=MAX_QUESTIONS)
    system: str | None = None
    settings: GenerationSettings = Field(default_factory=GenerationSettings)


class TriedAnswer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str
    base: str
    trained: str


class TryResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    answers: list[TriedAnswer]
    settings: GenerationSettings


def try_run(
    record: RunRecord,
    run_dir: Path,
    questions: list[str],
    settings: GenerationSettings,
    system: str | None = None,
    cancel_requested: Callable[[], bool] = lambda: False,
) -> TryResult:
    """Generate in this process (the subprocess calls this)."""
    from tunehive.core.evaluation.run import resolved_from_record

    if record.status != "finished":
        raise TunehiveError("evaluation.run_not_finished", run_id=record.config.run_id)
    # Only the prompt matters here; "json" is a check that needs no reference answer.
    items = [EvalItem(prompt=q, system=system, check="json") for q in questions]
    dataset_format: Literal["instruction", "chat"] = (
        "chat" if record.dataset.format == "chat" else "instruction"
    )
    answers = generate_answers(
        resolved_from_record(record),
        record.config.method,
        dataset_format,
        record.config.device,
        {TRAINED: run_dir / ADAPTER_DIR},
        items,
        settings,
        cancel_requested,
    )
    return TryResult(
        run_id=record.config.run_id,
        answers=[
            TriedAnswer(question=q, base=b, trained=t)
            for q, b, t in zip(questions, answers[BASE], answers[TRAINED], strict=True)
        ],
        settings=settings,
    )


class TryProcess:
    """Parent side: start the subprocess, wait, read the answers."""

    def __init__(
        self,
        job: TryJob,
        on_log: Callable[[str], None] | None = None,
        python: str = sys.executable,
    ) -> None:
        self.job = job

        def ignore(_event: Event) -> None:
            return None

        self._job = JobProcess(
            WORKER_MODULE,
            job_file=job.run_dir / JOB_FILE,
            cancel_file=job.run_dir / CANCEL_FILE,
            on_event=ignore,
            on_log=on_log,
            python=python,
        )

    def run(self) -> TryResult | None:
        """Blocks until done; None if cancelled. Raises the job's error otherwise."""
        (self.job.run_dir / ANSWERS_FILE).unlink(missing_ok=True)
        write_model_json(self.job.run_dir / JOB_FILE, self.job)
        self._job.start()
        result = self._job.wait()
        if result.status == "cancelled":
            return None
        if result.status != "finished":
            raise TunehiveError(result.error_code or "evaluation.unexpected_error")
        return TryResult.model_validate_json(
            (self.job.run_dir / ANSWERS_FILE).read_text(encoding="utf-8")
        )

    def cancel(self) -> None:
        self._job.cancel()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tunehive-try")
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--cancel-file", type=Path, required=True)
    args = parser.parse_args(argv)
    channel = ChildChannel()
    cancel_file: Path = args.cancel_file

    def fail(error_code: str) -> int:
        traceback.print_exc()
        channel.finish(JobResult(status="failed", error_code=error_code))
        return EXIT_FAILED

    try:
        job = TryJob.model_validate_json(args.job.read_text(encoding="utf-8"))
        record = read_run_record(job.run_dir)
        result = try_run(
            record, job.run_dir, job.questions, job.settings, job.system, cancel_file.exists
        )
        write_model_json(job.run_dir / ANSWERS_FILE, result)
    except JobCancelledError:
        channel.finish(JobResult(status="cancelled"))
        return 0
    except TunehiveError as exc:
        return fail(exc.key)
    except Exception:
        return fail("evaluation.unexpected_error")
    channel.finish(JobResult(status="finished"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
