"""The server side of training over SSH: ``tunehive-worker ssh COMMAND``.

    probe                          version, code fingerprint and GPU, as JSON
    upload RUN SHA256 < dataset    store the run's dataset, hash-checked
    start RUN < job.json           start training, detached from the SSH session
    events RUN --after N [--wait S] new events, then a state line
    cancel RUN                     ask the run to stop
    result RUN > result.zip        the finished run's adapter, run record and log
    clean RUN                      remove the run's files
    model-status MODEL [--revision R]  is the base model on the server? (JSON)
    model-staged MODEL             files of a model being sent that already arrived
    model-put MODEL FILE SHA256 < file  one file of a model, hash-checked
    model-done MODEL [--revision R]    put a completely sent model in place
    model-download MODEL [--revision R] download the model from Hugging Face there
    run RUN --root DIR             (internal) the detached runner

Each run lives in ``<root>/<run_id>/`` (``root`` is ``$TUNEHIVE_HOME/ssh-jobs``).
The runner trains in the usual training subprocess, appends its events to
``events.jsonl``, touches ``alive`` every few seconds and writes ``result.json`` at
the end. Because the runner is detached, a dropped connection or a closed Studio
does not stop training; the client reads the events again from where it was. A run
whose runner stopped touching ``alive`` without a result is reported as ``lost``.
Cancelling creates ``CANCEL`` in the run's folder; the runner then cancels the
training process the usual way (the run's cancel file, then a kill after a grace
period).
"""

import argparse
import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, BinaryIO, Literal, NoReturn

from pydantic import ValidationError

import tunehive
from tunehive.core.errors import MESSAGES, TunehiveError
from tunehive.core.fileio import write_model_json
from tunehive.core.jobs.child import EVENT_PREFIX
from tunehive.core.ssh.protocol import (
    ENDED_STATES,
    ERROR_PREFIX,
    EXIT_REFUSED,
    MAX_EVENTS_PER_ANSWER,
    MAX_MODEL_FILE_BYTES,
    MAX_WAIT_SECONDS,
    MODEL_REVISION_PATTERN,
    RUN_ID_PATTERN,
    SSH_PROTOCOL,
    STATE_PREFIX,
    JobStatus,
    ModelStatus,
    Refusal,
    ServerInfo,
    ServerResult,
    SshJob,
    StagedFiles,
    build_fingerprint,
    valid_model_file,
    valid_model_id,
)
from tunehive.protocol.jobs import MAX_UPLOAD_BYTES

log = logging.getLogger("tunehive.ssh.agent")

JOBS_DIR = "ssh-jobs"
MODELS_DIR = "models"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
JOB_FILE = "job.json"
EVENTS_FILE = "events.jsonl"
RESULT_FILE = "result.json"
RESULT_ARCHIVE = "result.zip"
ALIVE_FILE = "alive"
CANCEL_MARK = "CANCEL"
RUNNER_LOG = "runner.log"
DATA_DIR = "data"
INCOMING_SUFFIX = ".incoming"
MANIFEST_FILE = ".tunehive-incoming.json"
MARKER_FILE = ".tunehive-model.json"
ALIVE_SECONDS = 5.0
LOST_AFTER_SECONDS = 120.0
POLL_SECONDS = 1.0

Spawn = Callable[[list[str], Path], None]


def spawn_detached(args: list[str], log_path: Path) -> None:
    """Start a process that outlives this one and the SSH session."""
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True  # no SIGHUP when the SSH session ends
    with log_path.open("ab") as out:
        subprocess.Popen(
            args, stdin=subprocess.DEVNULL, stdout=out, stderr=out, close_fds=True, **kwargs
        )


class Agent:
    def __init__(
        self,
        root: Path,
        models_dir: Path | None = None,
        spawn: Spawn | None = None,
        model_store: Path | None = None,
    ):
        self.root = root
        self.models_dir = models_dir
        """Where training looks for models (None while the folder does not exist yet)."""
        self.model_store = model_store or models_dir or root.parent / MODELS_DIR
        """Where models are put: the same folder, made when the first model arrives."""
        self.spawn = spawn or spawn_detached

    def job_dir(self, run_id: str) -> Path:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            raise TunehiveError("ssh.invalid_run")
        return self.root / run_id

    def _existing(self, run_id: str) -> Path:
        job_dir = self.job_dir(run_id)
        if not job_dir.is_dir():
            raise TunehiveError("ssh.run_not_found")
        return job_dir

    # --- commands --------------------------------------------------------------------

    def probe(self) -> ServerInfo:
        from tunehive.core.models.hardware import detect_hardware

        self.root.mkdir(parents=True, exist_ok=True)
        try:
            free: int | None = shutil.disk_usage(self.root).free
        except OSError:
            free = None
        return ServerInfo(
            protocol=SSH_PROTOCOL,
            tunehive_version=tunehive.__version__,
            build=build_fingerprint(),
            platform=sys.platform,
            hardware=detect_hardware(),
            free_disk_bytes=free,
        )

    def upload(self, run_id: str, sha256: str, source: BinaryIO) -> None:
        """Store the dataset as ``data/<sha256>`` if its bytes match the hash."""
        job_dir = self.job_dir(run_id)
        if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
            raise TunehiveError("ssh.invalid_request")
        if (job_dir / JOB_FILE).exists():
            raise TunehiveError("ssh.run_exists")
        data = job_dir / DATA_DIR
        data.mkdir(parents=True, exist_ok=True)
        partial = data / "upload.part"
        digest = hashlib.sha256()
        size = 0
        with partial.open("wb") as out:
            while block := source.read(1024 * 1024):
                size += len(block)
                if size > MAX_UPLOAD_BYTES:
                    out.close()
                    partial.unlink(missing_ok=True)
                    raise TunehiveError("ssh.too_large")
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != sha256:
            partial.unlink(missing_ok=True)
            raise TunehiveError("job.dataset_mismatch")
        os.replace(partial, data / sha256)

    def start(self, run_id: str, job_json: bytes) -> None:
        from tunehive.core.sync.remote import dataset_file_name

        job_dir = self.job_dir(run_id)
        try:
            job = SshJob.model_validate_json(job_json)
        except ValidationError as exc:
            raise TunehiveError("ssh.invalid_request") from exc
        if job.run_id != run_id:
            raise TunehiveError("ssh.invalid_request")
        if (job_dir / JOB_FILE).exists():
            raise TunehiveError("ssh.run_exists")
        uploaded = job_dir / DATA_DIR / job.training.dataset_sha256
        if not uploaded.is_file():
            raise TunehiveError("ssh.dataset_missing")
        os.replace(uploaded, job_dir / DATA_DIR / dataset_file_name(job.training))
        write_model_json(job_dir / JOB_FILE, job)
        (job_dir / ALIVE_FILE).touch()
        args = [sys.executable, "-m", "tunehive.worker.cli", "ssh", "run", run_id]
        args += ["--root", str(self.root)]
        if self.models_dir is not None:
            args += ["--models-dir", str(self.models_dir)]
        self.spawn(args, job_dir / RUNNER_LOG)

    def status(self, run_id: str, after: int) -> tuple[list[str], JobStatus]:
        """New event lines after the first ``after``, and where the run stands."""
        job_dir = self._existing(run_id)
        if not (job_dir / JOB_FILE).is_file():
            raise TunehiveError("ssh.run_not_found")
        # Read the state first: once result.json exists, events.jsonl is complete.
        state = self._state(job_dir)
        lines = _complete_lines(job_dir / EVENTS_FILE)
        new = lines[after : after + MAX_EVENTS_PER_ANSWER]
        more = after + len(new) < len(lines)
        next_after = min(after, len(lines)) + len(new)
        if isinstance(state, ServerResult):
            return new, JobStatus(
                state=state.status,
                error_code=state.error_code,
                next_after=next_after,
                more=more,
                result_sha256=state.result_sha256,
                result_size=state.result_size,
            )
        if state == "lost":
            return new, JobStatus(
                state="lost", error_code="ssh.run_lost", next_after=next_after, more=more
            )
        return new, JobStatus(state="running", next_after=next_after, more=more)

    def _state(self, job_dir: Path) -> ServerResult | Literal["running", "lost"]:
        result_path = job_dir / RESULT_FILE
        if result_path.is_file():
            return ServerResult.model_validate_json(result_path.read_text(encoding="utf-8"))
        try:
            age = time.time() - (job_dir / ALIVE_FILE).stat().st_mtime
        except OSError:
            return "lost"
        return "running" if age < LOST_AFTER_SECONDS else "lost"

    def events(self, run_id: str, after: int, wait: float, out: BinaryIO) -> None:
        """Answer with new events; wait up to ``wait`` seconds for some to arrive."""
        deadline = time.monotonic() + max(0.0, min(wait, MAX_WAIT_SECONDS))
        while True:
            new, status = self.status(run_id, after)
            if new or status.state in ENDED_STATES or time.monotonic() >= deadline:
                break
            time.sleep(POLL_SECONDS)
        for line in new:
            out.write((EVENT_PREFIX + line + "\n").encode("utf-8"))
        out.write((STATE_PREFIX + status.model_dump_json() + "\n").encode("utf-8"))

    def cancel(self, run_id: str) -> None:
        (self._existing(run_id) / CANCEL_MARK).touch()

    def result(self, run_id: str, out: BinaryIO) -> None:
        job_dir = self._existing(run_id)
        state = self._state(job_dir)
        archive = job_dir / RESULT_ARCHIVE
        if not isinstance(state, ServerResult) or state.status != "finished":
            raise TunehiveError("job.result_missing")
        if not archive.is_file():
            raise TunehiveError("job.result_missing")
        with archive.open("rb") as source:
            shutil.copyfileobj(source, out, 1024 * 1024)

    def clean(self, run_id: str) -> None:
        job_dir = self.job_dir(run_id)
        if job_dir.is_dir() and self._state(job_dir) == "running":
            raise TunehiveError("ssh.run_active")
        shutil.rmtree(job_dir, ignore_errors=True)

    # --- the detached runner ---------------------------------------------------------

    def run(self, run_id: str) -> ServerResult:
        """Train the run to the end; always leaves ``result.json`` behind."""
        job_dir = self._existing(run_id)
        stop = threading.Event()
        keep_alive = threading.Thread(target=_keep_alive, args=(job_dir, stop), daemon=True)
        keep_alive.start()
        try:
            result = self._train(job_dir)
        except TunehiveError as exc:
            log.exception("run %s failed", run_id)
            result = ServerResult(status="failed", error_code=exc.key)
        except Exception:
            log.exception("run %s failed unexpectedly", run_id)
            result = ServerResult(status="failed", error_code="training.unexpected_error")
        finally:
            stop.set()
        write_model_json(job_dir / RESULT_FILE, result)
        return result

    def _train(self, job_dir: Path) -> ServerResult:
        from tunehive.core.sync.remote import (
            dataset_file_name,
            file_sha256,
            pack_result,
            server_training_config,
        )
        from tunehive.core.training.process import TrainingProcess
        from tunehive.protocol.events import Event, dump_event

        job = SshJob.model_validate_json((job_dir / JOB_FILE).read_text(encoding="utf-8"))
        if (job_dir / CANCEL_MARK).exists():
            return ServerResult(status="cancelled")
        dataset = job_dir / DATA_DIR / dataset_file_name(job.training)
        config = server_training_config(
            (job.actor, job.assistant_id, job.run_id),
            job.training,
            job_dir,
            dataset,
            self.models_dir,
        )
        config.output_dir.mkdir(parents=True, exist_ok=True)
        lock = threading.Lock()
        with (
            (job_dir / EVENTS_FILE).open("a", encoding="utf-8", newline="\n") as events,
            (config.output_dir / "train.log").open("a", encoding="utf-8") as train_log,
        ):

            def on_event(event: Event) -> None:
                with lock:
                    events.write(dump_event(event) + "\n")
                    events.flush()

            def on_log(line: str) -> None:
                train_log.write(line + "\n")

            process = TrainingProcess(config, on_event, on_log)
            process.start()
            while True:
                try:
                    process.wait(timeout=POLL_SECONDS)
                    break
                except subprocess.TimeoutExpired:
                    if (job_dir / CANCEL_MARK).exists() and not process.cancel_requested:
                        process.cancel()
        result = process.result
        assert result is not None
        if result.status != "finished":
            return ServerResult(status=result.status, error_code=result.error_code)
        archive = job_dir / RESULT_ARCHIVE
        sha = pack_result(config.output_dir, archive)
        assert sha == file_sha256(archive)
        return ServerResult(
            status="finished", result_sha256=sha, result_size=archive.stat().st_size
        )

    # --- base models ------------------------------------------------------------------
    # A model lives in ``<model_store>/<org>/<name>/``, where training finds it (see
    # ``model_on_server``). Files being sent go to ``<org>/<name>.incoming/`` first; the
    # folder replaces the old one only when ``model-done`` finds it complete.

    def _model_dirs(self, model_id: str) -> tuple[Path, Path]:
        if not valid_model_id(model_id):
            raise TunehiveError("ssh.invalid_request")
        org, name = model_id.split("/")
        folder = self.model_store / org / name
        return folder, folder.with_name(name + INCOMING_SUFFIX)

    def model_status(self, model_id: str, revision: str | None) -> ModelStatus:
        folder, _incoming = self._model_dirs(model_id)
        free = _free_disk(self.model_store)
        if (folder / "config.json").is_file():
            marker = _read_marker(folder)
            return ModelStatus(
                state="ready",
                revision=marker.get("revision") if marker else None,
                size_bytes=_folder_size(folder),
                free_disk_bytes=free,
            )
        if _in_hf_cache(model_id, revision):
            return ModelStatus(state="cached", revision=revision, free_disk_bytes=free)
        return ModelStatus(state="missing", free_disk_bytes=free)

    def model_staged(self, model_id: str) -> StagedFiles:
        _folder, incoming = self._model_dirs(model_id)
        return StagedFiles(files=_read_manifest(incoming))

    def model_put(self, model_id: str, name: str, sha256: str, source: BinaryIO) -> None:
        """One file of a model sent from the client, kept only if its bytes match."""
        _folder, incoming = self._model_dirs(model_id)
        if not valid_model_file(name) or not SHA256_PATTERN.fullmatch(sha256):
            raise TunehiveError("ssh.invalid_request")
        target = incoming.joinpath(*name.split("/"))
        if not target.resolve().is_relative_to(incoming.resolve()):
            raise TunehiveError("ssh.invalid_request")
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        digest = hashlib.sha256()
        size = 0
        with partial.open("wb") as out:
            while block := source.read(1024 * 1024):
                size += len(block)
                if size > MAX_MODEL_FILE_BYTES:
                    out.close()
                    partial.unlink(missing_ok=True)
                    raise TunehiveError("ssh.too_large")
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != sha256:
            partial.unlink(missing_ok=True)
            raise TunehiveError("ssh.model_damaged")
        os.replace(partial, target)
        manifest = _read_manifest(incoming)
        manifest[name] = sha256
        write_model_json(incoming / MANIFEST_FILE, StagedFiles(files=manifest))

    def model_done(self, model_id: str, revision: str | None) -> ModelStatus:
        """Put a completely sent (or downloaded) model in place of the old copy."""
        folder, incoming = self._model_dirs(model_id)
        if not (incoming / "config.json").is_file():
            raise TunehiveError("ssh.model_incomplete")
        (incoming / MANIFEST_FILE).unlink(missing_ok=True)
        marker = {"model_id": model_id, "revision": revision}
        (incoming / MARKER_FILE).write_text(json.dumps(marker) + "\n", encoding="utf-8")
        old = folder.with_name(folder.name + ".old")
        if old.exists():
            shutil.rmtree(old)
        if folder.exists():
            os.replace(folder, old)
        os.replace(incoming, folder)
        shutil.rmtree(old, ignore_errors=True)
        log.info("model %s (%s) is ready", model_id, revision or "no revision")
        return self.model_status(model_id, revision)

    def model_download(self, model_id: str, revision: str | None) -> ModelStatus:
        """Download the model from Hugging Face on the server (the user asked for it)."""
        _folder, incoming = self._model_dirs(model_id)
        if revision is not None and not MODEL_REVISION_PATTERN.fullmatch(revision):
            raise TunehiveError("ssh.invalid_request")
        from huggingface_hub import snapshot_download

        incoming.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(model_id, revision=revision, local_dir=incoming)
        except Exception as exc:
            log.warning("downloading %s failed: %s", model_id, exc)
            raise TunehiveError("ssh.model_download_failed") from exc
        shutil.rmtree(incoming / ".cache", ignore_errors=True)  # huggingface_hub's own notes
        return self.model_done(model_id, revision)


def _keep_alive(job_dir: Path, stop: threading.Event) -> None:
    while not stop.is_set():
        with contextlib.suppress(OSError):
            (job_dir / ALIVE_FILE).touch()
        stop.wait(ALIVE_SECONDS)


def _complete_lines(path: Path) -> list[str]:
    """The file's lines that end in a newline (the last one may still be written)."""
    try:
        text = path.read_bytes().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return []
    lines = text.split("\n")
    return [line for line in lines[:-1] if line.strip()]


def _free_disk(path: Path) -> int | None:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


def _folder_size(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def _read_marker(folder: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((folder / MARKER_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _read_manifest(incoming: Path) -> dict[str, str]:
    try:
        return dict(
            StagedFiles.model_validate_json(
                (incoming / MANIFEST_FILE).read_text(encoding="utf-8")
            ).files
        )
    except (OSError, ValidationError):
        return {}


def _in_hf_cache(model_id: str, revision: str | None) -> bool:
    """Whether the server's Hugging Face cache has the model (no network access)."""
    from huggingface_hub import try_to_load_from_cache

    try:
        found = try_to_load_from_cache(model_id, "config.json", revision=revision)
    except Exception:
        return False
    return isinstance(found, str)


# --- command line --------------------------------------------------------------------


def default_root() -> Path:
    from tunehive.core.identity import tunehive_home

    return tunehive_home() / JOBS_DIR


def default_model_store() -> Path:
    from tunehive.core.identity import tunehive_home

    return tunehive_home() / MODELS_DIR


def default_models_dir() -> Path | None:
    """``$TUNEHIVE_HOME/models``, if the server keeps models there (as ``<org>/<name>``)."""
    from tunehive.core.identity import tunehive_home

    path = tunehive_home() / MODELS_DIR
    return path if path.is_dir() else None


def main(
    argv: Sequence[str],
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    root: Path | None = None,
    models_dir: Path | None = None,
    spawn: Spawn | None = None,
) -> int:
    """Run one command; ``0`` on success, :data:`EXIT_REFUSED` with an error line."""
    source = stdin if stdin is not None else sys.stdin.buffer
    out = stdout if stdout is not None else sys.stdout.buffer
    parser = _Parser(prog="tunehive-worker ssh")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("probe")
    upload = commands.add_parser("upload")
    upload.add_argument("run_id")
    upload.add_argument("sha256")
    for name in ("start", "cancel", "result", "clean"):
        commands.add_parser(name).add_argument("run_id")
    for name in ("model-status", "model-download", "model-done"):
        model = commands.add_parser(name)
        model.add_argument("model_id")
        model.add_argument("--revision", default=None)
    commands.add_parser("model-staged").add_argument("model_id")
    put = commands.add_parser("model-put")
    put.add_argument("model_id")
    put.add_argument("name")
    put.add_argument("sha256")
    events = commands.add_parser("events")
    events.add_argument("run_id")
    events.add_argument("--after", type=int, default=0)
    events.add_argument("--wait", type=float, default=0.0)
    run = commands.add_parser("run")
    run.add_argument("run_id")
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--models-dir", type=Path, default=None)
    try:
        args = parser.parse_args(list(argv))
    except TunehiveError as exc:
        return _refuse(out, exc)
    if args.command == "run":
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        result = Agent(args.root, args.models_dir).run(args.run_id)
        return 0 if result.status != "failed" else 1
    agent = Agent(
        root or default_root(),
        models_dir if root is not None else default_models_dir(),
        spawn,
        model_store=None if root is not None else default_model_store(),
    )
    try:
        revision = getattr(args, "revision", None)
        if revision is not None and not MODEL_REVISION_PATTERN.fullmatch(revision):
            raise TunehiveError("ssh.invalid_request")  # every model command, not just download
        match args.command:
            case "probe":
                out.write((agent.probe().model_dump_json() + "\n").encode("utf-8"))
            case "upload":
                agent.upload(args.run_id, args.sha256, source)
            case "start":
                agent.start(args.run_id, source.read(1024 * 1024))
            case "events":
                agent.events(args.run_id, max(0, args.after), args.wait, out)
            case "cancel":
                agent.cancel(args.run_id)
            case "result":
                agent.result(args.run_id, out)
            case "clean":
                agent.clean(args.run_id)
            case "model-status":
                status = agent.model_status(args.model_id, args.revision)
                out.write((status.model_dump_json() + "\n").encode("utf-8"))
            case "model-staged":
                staged = agent.model_staged(args.model_id)
                out.write((staged.model_dump_json() + "\n").encode("utf-8"))
            case "model-put":
                agent.model_put(args.model_id, args.name, args.sha256, source)
            case "model-done":
                status = agent.model_done(args.model_id, args.revision)
                out.write((status.model_dump_json() + "\n").encode("utf-8"))
            case "model-download":
                status = agent.model_download(args.model_id, args.revision)
                out.write((status.model_dump_json() + "\n").encode("utf-8"))
    except TunehiveError as exc:
        return _refuse(out, exc)
    out.flush()
    return 0


class _Parser(argparse.ArgumentParser):
    """Refuses bad arguments with a message key instead of exiting."""

    def error(self, message: str) -> NoReturn:
        raise TunehiveError("ssh.invalid_request")


def _refuse(out: BinaryIO, exc: TunehiveError) -> int:
    key = exc.key if exc.key in MESSAGES else "ssh.server_error"
    params = {k: str(v)[:200] for k, v in exc.params.items()}
    refusal = Refusal(key=key, params=params)
    out.write((ERROR_PREFIX + json.dumps(refusal.model_dump()) + "\n").encode("utf-8"))
    out.flush()
    return EXIT_REFUSED
