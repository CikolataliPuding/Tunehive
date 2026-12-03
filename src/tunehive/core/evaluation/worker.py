"""Entry point of the evaluation subprocess. Protocol: see ``tunehive.core.jobs.child``."""

import argparse
import sys
import traceback
from pathlib import Path

from tunehive.core.errors import TunehiveError
from tunehive.core.jobs.awake import stay_awake
from tunehive.core.jobs.child import ChildChannel, JobCancelledError, JobResult

EXIT_FAILED = 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tunehive-evaluation-worker")
    parser.add_argument("--job", type=Path, required=True, help="EvaluationJob JSON file")
    parser.add_argument("--cancel-file", type=Path, required=True)
    args = parser.parse_args(argv)

    channel = ChildChannel()
    stay_awake()  # a long job must not stop because the computer went to sleep
    cancel_file: Path = args.cancel_file

    def fail(error_code: str) -> int:
        traceback.print_exc()
        channel.finish(JobResult(status="failed", error_code=error_code))
        return EXIT_FAILED

    try:
        from tunehive.core.assistants.project import Project
        from tunehive.core.assistants.versions import (
            evaluate_documents_only,
            evaluate_for_version,
        )
        from tunehive.core.evaluation.evalset import load_eval_set
        from tunehive.core.evaluation.process import EvaluationJob

        job = EvaluationJob.model_validate_json(args.job.read_text(encoding="utf-8"))
        project = Project.open(job.project_root)
        eval_set = load_eval_set(job.eval_set_path)
        if job.run_id is not None:
            evaluate_for_version(
                project,
                job.assistant_id,
                job.run_id,
                eval_set,
                actor=job.actor,
                sink=channel.emit,
                settings=job.settings,
                cancel_requested=cancel_file.exists,
            )
        else:
            assert job.base_model is not None  # checked by EvaluationJob
            evaluate_documents_only(
                project,
                job.assistant_id,
                job.base_model,
                eval_set,
                actor=job.actor,
                sink=channel.emit,
                device=job.device,
                settings=job.settings,
                cancel_requested=cancel_file.exists,
            )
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
