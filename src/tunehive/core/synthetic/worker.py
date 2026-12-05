"""Entry point of the question generation subprocess. Protocol: ``tunehive.core.jobs.child``."""

import argparse
import sys
import traceback
from pathlib import Path

from tunehive.core.errors import TunehiveError
from tunehive.core.jobs.awake import stay_awake
from tunehive.core.jobs.child import ChildChannel, JobCancelledError, JobResult

EXIT_FAILED = 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tunehive-questions-worker")
    parser.add_argument("--job", type=Path, required=True, help="QuestionJob JSON file")
    parser.add_argument("--cancel-file", type=Path, required=True)
    args = parser.parse_args(argv)

    channel = ChildChannel()
    stay_awake()
    cancel_file: Path = args.cancel_file

    def fail(error_code: str) -> int:
        traceback.print_exc()
        channel.finish(JobResult(status="failed", error_code=error_code))
        return EXIT_FAILED

    def progress(kept: int, wanted: int, asked: int, available: int) -> None:
        from tunehive.core.synthetic.process import PROGRESS_PREFIX

        # stderr is the log; the parent picks these lines out of it.
        print(f"{PROGRESS_PREFIX}{kept} {wanted} {asked} {available}", file=sys.stderr, flush=True)

    try:
        from tunehive.core.assistants.project import Project
        from tunehive.core.synthetic.process import QuestionJob
        from tunehive.core.synthetic.run import generate_questions

        job = QuestionJob.model_validate_json(args.job.read_text(encoding="utf-8"))
        generate_questions(
            Project.open(job.project_root),
            job.assistant_id,
            job.model,
            actor=job.actor,
            sink=channel.emit,
            settings=job.settings,
            device=job.device,
            generation_id=job.generation_id,
            cancel_requested=cancel_file.exists,
            progress=progress,
        )
    except JobCancelledError:
        channel.finish(JobResult(status="cancelled"))
        return 0
    except TunehiveError as exc:
        return fail(exc.key)
    except Exception:
        return fail("questions.unexpected_error")
    channel.finish(JobResult(status="finished"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
