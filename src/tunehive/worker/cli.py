"""``tunehive-worker``: run Tunehive training jobs on this machine for the team.

    tunehive-worker connect URL [--token-stdin]   the worker token from `tunehive-hub worker add`
    tunehive-worker status
    tunehive-worker run [--work-dir DIR] [--models-dir DIR] [--keep-files]
    tunehive-worker ssh ...                       used by Studio and the CLI over SSH

The connection is saved in ``~/.tunehive/worker.json`` (``$TUNEHIVE_HOME`` changes
the folder), never in a project. The worker only connects out to the Hub; training
data arrives from the Hub and the result goes back to it. A server without internet
access can keep models in ``--models-dir`` as ``<org>/<name>`` folders.

``tunehive-worker ssh`` is not for people: Studio and ``tunehive train --ssh`` run it
over SSH to train on a personal server without a Hub (see ``tunehive.core.ssh``).
Such a server keeps models for offline use in ``~/.tunehive/models/<org>/<name>``.
"""

import argparse
import getpass
import logging
import signal
import sys
from collections.abc import Sequence
from pathlib import Path
from types import FrameType

from pydantic import ValidationError

from tunehive.core.errors import TunehiveError
from tunehive.core.fileio import write_model_json
from tunehive.core.identity import tunehive_home
from tunehive.core.sync.client import WorkerClient
from tunehive.core.sync.connection import (
    WORKER_CA_FILE,
    HubConnection,
    ca_context,
    install_ca_bundle,
)

WORKER_FILE = "worker.json"
EXIT_ERROR = 1
EXIT_BAD_INPUT = 2


def worker_file(home: Path | None = None) -> Path:
    return (home or tunehive_home()) / WORKER_FILE


def load_worker_connection(home: Path | None = None) -> HubConnection | None:
    path = worker_file(home)
    if not path.is_file():
        return None
    return HubConnection.model_validate_json(path.read_text(encoding="utf-8"))


def default_work_dir() -> Path:
    return tunehive_home() / "worker"


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list[:1] == ["ssh"]:
        from tunehive.core.ssh.agent import main as ssh_main

        return ssh_main(args_list[1:])
    parser = argparse.ArgumentParser(prog="tunehive-worker", description="Tunehive training worker")
    commands = parser.add_subparsers(dest="command", required=True)
    connect = commands.add_parser("connect", help="save the Hub address and this worker's token")
    connect.add_argument("url")
    connect.add_argument("--token-stdin", action="store_true", help="read the token from stdin")
    connect.add_argument(
        "--ca-bundle",
        type=Path,
        default=None,
        metavar="FILE",
        help="PEM file with your organization's CA, for a Hub whose https "
        "certificate it signed (copied next to the connection, never into a project)",
    )
    commands.add_parser("status", help="show the saved connection and check it")
    run = commands.add_parser("run", help="take and train jobs until stopped (Ctrl+C)")
    run.add_argument("--work-dir", type=Path, default=None)
    run.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="folder with models as <org>/<name>, used before Hugging Face",
    )
    run.add_argument(
        "--keep-files", action="store_true", help="keep each job's files after it is reported"
    )
    args = parser.parse_args(args_list)
    try:
        match args.command:
            case "connect":
                return _connect(args.url, args.token_stdin, args.ca_bundle)
            case "status":
                return _status()
            case _:
                return _run(args.work_dir or default_work_dir(), args.keep_files, args.models_dir)
    except TunehiveError as exc:
        print(exc.message, file=sys.stderr)
        return EXIT_ERROR


def _connect(url: str, token_stdin: bool, ca_bundle: Path | None = None) -> int:
    if ca_bundle is not None:
        ca_context(ca_bundle)  # a plain message now, before asking for the token
    token = sys.stdin.readline().strip() if token_stdin else getpass.getpass("Worker token: ")
    ca = str(ca_bundle.resolve()) if ca_bundle is not None else None
    try:
        connection = HubConnection(url=url, token=token, ca_bundle=ca)
    except ValidationError:
        print("That address or token can't be used.", file=sys.stderr)
        return EXIT_BAD_INPUT
    from tunehive.core.models.hardware import detect_hardware
    from tunehive.protocol.jobs import WorkerHardware, WorkerHello

    hardware = detect_hardware()
    with WorkerClient(connection) as client:
        client.heartbeat(
            WorkerHello(
                hardware=WorkerHardware(
                    device=hardware.device,
                    device_name=hardware.device_name,
                    total_memory_bytes=hardware.total_memory_bytes,
                )
            )
        )
    if ca_bundle is not None:
        installed = install_ca_bundle(ca_bundle, name=WORKER_CA_FILE)
        connection = connection.model_copy(update={"ca_bundle": str(installed)})
    write_model_json(worker_file(), connection)
    print(f"Connected to {connection.url} (token {connection.masked_token()}).")
    print("Start taking jobs with: tunehive-worker run")
    return 0


def _status() -> int:
    connection = load_worker_connection()
    if connection is None:
        print("Not connected. Use: tunehive-worker connect URL")
        return EXIT_ERROR
    print(f"Hub: {connection.url} (token {connection.masked_token()})")
    return 0


def _run(work_dir: Path, keep_files: bool, models_dir: Path | None) -> int:
    connection = load_worker_connection()
    if connection is None:
        print("Not connected. Use: tunehive-worker connect URL", file=sys.stderr)
        return EXIT_ERROR
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from tunehive.core.jobs.awake import stay_awake
    from tunehive.core.models.hardware import detect_hardware
    from tunehive.worker.loop import WorkerLoop

    work_dir = work_dir.expanduser().resolve()
    if work_dir == Path(work_dir.anchor):
        print("Choose a folder for the worker's files, not a drive's root.", file=sys.stderr)
        return EXIT_BAD_INPUT
    stay_awake("Tunehive worker is waiting for training jobs")
    hardware = detect_hardware()
    work_dir.mkdir(parents=True, exist_ok=True)
    loop = WorkerLoop(
        WorkerClient(connection),
        hardware,
        work_dir,
        make_client=lambda: WorkerClient(connection),
        keep_files=keep_files,
        say=lambda line: print(line, flush=True),
        models_dir=models_dir,
    )
    interrupts = 0

    def stop(_signum: int, _frame: FrameType | None) -> None:
        nonlocal interrupts
        interrupts += 1
        if interrupts == 1 and loop.busy:
            print("Finishing the running job first (Ctrl+C again to cancel it)...", flush=True)
            loop.stopping.set()
        elif interrupts >= 1:
            print("Cancelling the running job and stopping...", flush=True)
            loop.stopping.set()
            if loop.runner is not None:
                loop.runner.cancel()

    signal.signal(signal.SIGINT, stop)
    device = hardware.device_name or hardware.device.upper()
    print(f"Worker on {device}, connected to {connection.url}. Waiting for jobs...", flush=True)
    loop.run_forever()
    loop.shutdown(cancel_running=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
