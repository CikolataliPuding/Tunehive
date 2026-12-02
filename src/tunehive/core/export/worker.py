"""Entry point of the export subprocess. Protocol: see ``tunehive.core.jobs.child``."""

import argparse
import sys
import traceback
from pathlib import Path

from tunehive.core.errors import TunehiveError
from tunehive.core.jobs.awake import stay_awake
from tunehive.core.jobs.child import ChildChannel, JobCancelledError, JobResult

EXIT_FAILED = 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tunehive-export-worker")
    parser.add_argument("--job", type=Path, required=True, help="ExportJob JSON file")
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
        from tunehive.core.export.export import export_version
        from tunehive.core.export.process import ExportJob

        job = ExportJob.model_validate_json(args.job.read_text(encoding="utf-8"))
        export_version(
            Project.open(job.project_root),
            job.assistant_id,
            job.version_id,
            job.out_dir,
            export_format=job.export_format,
            dtype=job.dtype,
            actor=job.actor,
            cancel_requested=cancel_file.exists,
        )
    except JobCancelledError:
        channel.finish(JobResult(status="cancelled"))
        return 0
    except TunehiveError as exc:
        return fail(exc.key)
    except MemoryError:
        return fail("export.out_of_memory")
    except Exception:
        return fail("export.unexpected_error")
    channel.finish(JobResult(status="finished"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
