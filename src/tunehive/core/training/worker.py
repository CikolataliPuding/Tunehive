"""Entry point of the training subprocess. Protocol: see ``tunehive.core.jobs.child``.

Exit code 0 means the run finished or was cancelled; anything else is a failure.
"""

import argparse
import sys
import traceback
from pathlib import Path

from tunehive.core.errors import TunehiveError
from tunehive.core.jobs.awake import stay_awake
from tunehive.core.jobs.child import ChildChannel, JobResult
from tunehive.protocol.events import TrainingFailed, TrainingFailedPayload

EXIT_FAILED = 1
EXIT_BAD_CONFIG = 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tunehive-training-worker")
    parser.add_argument("--job", type=Path, required=True, help="TrainingConfig JSON file")
    parser.add_argument("--cancel-file", type=Path, required=True)
    args = parser.parse_args(argv)

    channel = ChildChannel()
    stay_awake()  # a long job must not stop because the computer went to sleep
    cancel_file: Path = args.cancel_file

    from tunehive.core.training.config import TrainingConfig

    try:
        config = TrainingConfig.model_validate_json(args.job.read_text(encoding="utf-8"))
    except Exception:
        traceback.print_exc()
        channel.finish(JobResult(status="failed", error_code="training.unexpected_error"))
        return EXIT_BAD_CONFIG

    def fail(error_code: str) -> int:
        channel.emit(
            TrainingFailed(
                actor=config.actor,
                assistant_id=config.assistant_id,
                run_id=config.run_id,
                payload=TrainingFailedPayload(error_code=error_code),
            )
        )
        channel.finish(JobResult(status="failed", error_code=error_code))
        return EXIT_FAILED

    from tunehive.core.training.runner import run_training

    try:
        outcome = run_training(config, channel.emit, cancel_file.exists)
    except TunehiveError as exc:
        traceback.print_exc()
        return fail(exc.key)
    except Exception:
        traceback.print_exc()
        return fail("training.unexpected_error")
    channel.finish(JobResult(status=outcome.status))
    return 0


if __name__ == "__main__":
    sys.exit(main())
