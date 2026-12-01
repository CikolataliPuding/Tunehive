"""Entry point of the training subprocess.

Protocol with the parent process:

* stdout carries only event lines: ``EVENT_PREFIX`` + one JSON event, UTF-8.
  Anything libraries print (including C-level writes to fd 1) goes to stderr instead.
* stderr carries logs and tracebacks.
* Cancelling: the parent creates the file given by ``--cancel-file``; the worker
  checks for it after every step and stops gracefully. (Not stdin: on Windows a
  thread blocked reading a stdin pipe can deadlock other I/O in the process.)
* stdin is not used.

Exit code 0 means the run finished or was cancelled; anything else is a failure.
"""

import argparse
import os
import sys
import traceback
from pathlib import Path
from typing import TextIO

from tunehive.core.errors import TunehiveError
from tunehive.protocol.events import Event, TrainingFailed, TrainingFailedPayload, dump_event

EVENT_PREFIX = "@@tunehive-event "
EXIT_FAILED = 1
EXIT_BAD_CONFIG = 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tunehive-training-worker")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cancel-file", type=Path, required=True)
    args = parser.parse_args(argv)

    events_out = _claim_stdout()
    cancel_file: Path = args.cancel_file

    from tunehive.core.training.config import TrainingConfig

    try:
        config = TrainingConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    except Exception:
        traceback.print_exc()
        return EXIT_BAD_CONFIG

    def sink(event: Event) -> None:
        events_out.write(EVENT_PREFIX + dump_event(event) + "\n")
        events_out.flush()

    def fail(error_code: str) -> int:
        sink(
            TrainingFailed(
                actor=config.actor,
                assistant_id=config.assistant_id,
                run_id=config.run_id,
                payload=TrainingFailedPayload(error_code=error_code),
            )
        )
        return EXIT_FAILED

    from tunehive.core.training.runner import run_training

    try:
        run_training(config, sink, cancel_file.exists)
    except TunehiveError as exc:
        traceback.print_exc()
        return fail(exc.key)
    except Exception:
        traceback.print_exc()
        return fail("training.unexpected_error")
    return 0


def _claim_stdout() -> TextIO:
    """Keep the real stdout for events; send everything else written to it to stderr."""
    sys.stdout.flush()
    events_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return open(events_fd, "w", encoding="utf-8", newline="\n", buffering=1)


if __name__ == "__main__":
    sys.exit(main())
