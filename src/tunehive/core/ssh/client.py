"""The local side of training over SSH: check a server, start, follow, cancel, fetch.

A run on a server lives in the local project like any other run: ``config.json``
holds the local settings, ``ssh.json`` notes the server and how far its events were
read. The events go into the local event log, so the run list, the training view and
the audit trail treat it like a local run. If the server reports that the run ended
(or its runner disappeared) without a final training event, this side records
``training.failed`` / ``training.cancelled`` for it, as for a local subprocess.
"""

import logging
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError

import tunehive
from tunehive.core.errors import MESSAGES, TunehiveError
from tunehive.core.eventlog.store import EventLog
from tunehive.core.fileio import write_model_json
from tunehive.core.jobs.child import EVENT_PREFIX
from tunehive.core.ssh.hosts import check_host
from tunehive.core.ssh.protocol import (
    ENDED_STATES,
    ERROR_PREFIX,
    EXIT_REFUSED,
    RUN_ID_PATTERN,
    SSH_PROTOCOL,
    STATE_PREFIX,
    JobStatus,
    Refusal,
    ServerInfo,
    SshJob,
    build_fingerprint,
)
from tunehive.core.ssh.transport import (
    COMMAND_NOT_FOUND,
    SSH_FAILED,
    OpenSshRunner,
    SshRunner,
    connection_error,
)
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.process import CONFIG_FILE
from tunehive.protocol.events import (
    Event,
    TrainingCancelled,
    TrainingCancelledPayload,
    TrainingFailed,
    TrainingFailedPayload,
    TrainingProgress,
    parse_event,
)
from tunehive.protocol.jobs import is_run_event

logger = logging.getLogger("tunehive.ssh")

SSH_FILE = "ssh.json"
REMOTE_COMMAND = 'PATH="$HOME/.local/bin:$PATH" tunehive-worker ssh'
"""``uv tool install`` puts ``tunehive-worker`` in ``~/.local/bin``, which
non-interactive SSH shells often leave out of ``PATH``."""
INSTALL_DIR = ".tunehive/install"
UV_MISSING = 42
WHEEL_NAME = re.compile(r"^tunehive-[A-Za-z0-9._+-]+\.whl$")
INSTALL_SCRIPT = (
    'export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"; '
    "command -v uv >/dev/null 2>&1 || exit {uv_missing}; "
    'mkdir -p "$HOME/{dir}" && cat > "$HOME/{dir}/{wheel}" && '
    'uv tool install --force --python 3.12 "$HOME/{dir}/{wheel}"'
)
UV_INSTALLER_URL = "https://astral.sh/uv/install.sh"
"""uv's official installer: it puts ``uv`` in ``~/.local/bin``, without root."""
NO_DOWNLOADER = 43
UV_INSTALL_SCRIPT = (
    'export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"; '
    "command -v uv >/dev/null 2>&1 && exit 0; "
    "if command -v curl >/dev/null 2>&1; then curl -LsSf {url} | sh; "
    "elif command -v wget >/dev/null 2>&1; then wget -qO- {url} | sh; "
    "else exit {no_downloader}; fi; "
    'export PATH="$HOME/.local/bin:$PATH"; uv --version'
)
UV_INSTALL_TIMEOUT = 600.0
PROBE_TIMEOUT = 180.0  # the first import of torch on a cold server can be slow
COMMAND_TIMEOUT = 120.0
INSTALL_TIMEOUT = 3600.0
_TERMINAL_TYPES = frozenset({"training.finished", "training.failed", "training.cancelled"})


class SshRun(BaseModel):
    """Which server a local run trains on, saved as ``ssh.json`` in the run folder."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    host: str
    started_at: AwareDatetime
    events_after: int = 0
    """How many of the server's events are already in the local log."""
    state: Literal["running", "finished", "failed", "cancelled", "lost"] = "running"
    error_code: str | None = None
    terminal_seen: bool = False
    last_step: int = 0
    cancel_requested: bool = False
    fetched: bool = False
    """True once the result is in the run folder."""


@dataclass(frozen=True)
class ServerCheck:
    info: ServerInfo
    same_build: bool
    """False if the server runs other code of the same version (a developer checkout)."""


@dataclass
class SshPoll:
    run: SshRun
    new: list[Event] = field(default_factory=list)

    @property
    def ended(self) -> bool:
        return self.run.state in ENDED_STATES


class SshServer:
    """One server, reached as ``ssh HOST`` with the user's own SSH settings."""

    def __init__(self, host: str, runner: SshRunner | None = None) -> None:
        self.host = check_host(host)
        self.runner: SshRunner = runner or OpenSshRunner()

    def call(
        self,
        args: list[str],
        *,
        stdin: Path | None = None,
        stdout: Path | None = None,
        timeout: float | None = COMMAND_TIMEOUT,
    ) -> str:
        """Run ``tunehive-worker ssh ARGS`` on the server; returns its text output."""
        command = REMOTE_COMMAND + " " + " ".join(shlex.quote(a) for a in args)
        result = self.runner.run(self.host, command, stdin=stdin, stdout=stdout, timeout=timeout)
        output = result.stdout
        if result.returncode != 0 and stdout is not None and stdout.is_file():
            output = stdout.read_bytes()[:65536]  # the error line went into the file
        text = output.decode("utf-8", errors="replace")
        if result.returncode == 0:
            return text
        if result.returncode == SSH_FAILED:
            raise connection_error(self.host, result.stderr)
        if result.returncode == COMMAND_NOT_FOUND:
            raise TunehiveError("ssh.tunehive_missing", host=self.host)
        if result.returncode == EXIT_REFUSED:
            raise _refusal(text, self.host)
        logger.warning(
            "tunehive-worker ssh %s on %s exited with %d: %s",
            args[0],
            self.host,
            result.returncode,
            result.stderr.strip()[-2000:],
        )
        raise TunehiveError("ssh.server_error", host=self.host)

    def probe(self) -> ServerInfo:
        text = self.call(["probe"], timeout=PROBE_TIMEOUT)
        try:
            return ServerInfo.model_validate_json(text.strip().splitlines()[-1])
        except (ValidationError, IndexError) as exc:
            raise TunehiveError("ssh.server_error", host=self.host) from exc

    def check(self) -> ServerCheck:
        """Probe the server; raises ``ssh.version_mismatch`` unless it can train our runs."""
        info = self.probe()
        if info.protocol != SSH_PROTOCOL or info.tunehive_version != tunehive.__version__:
            raise TunehiveError(
                "ssh.version_mismatch",
                host=self.host,
                remote=info.tunehive_version,
                local=tunehive.__version__,
            )
        return ServerCheck(info=info, same_build=info.build == build_fingerprint())


_PARAM_NAME = re.compile(r"^[a-z_]{1,32}$")
MAX_PARAM = 120


def _refusal(text: str, host: str) -> TunehiveError:
    for line in text.splitlines():
        if line.startswith(ERROR_PREFIX):
            try:
                refusal = Refusal.model_validate_json(line[len(ERROR_PREFIX) :])
            except ValidationError:
                break
            if refusal.key in MESSAGES:
                # The server's own words only fill the message's other blanks: the host is
                # ours, and every value is short plain text.
                params = {
                    name: str(value)[:MAX_PARAM]
                    for name, value in refusal.params.items()
                    if name != "host" and _PARAM_NAME.fullmatch(name)
                }
                return TunehiveError(refusal.key, host=host, **params)
            break
    return TunehiveError("ssh.server_error", host=host)


# --- runs --------------------------------------------------------------------------------


def read_ssh_run(run_dir: Path) -> SshRun | None:
    path = run_dir / SSH_FILE
    if not path.is_file():
        return None
    return SshRun.model_validate_json(path.read_text(encoding="utf-8"))


def save_ssh_run(run_dir: Path, run: SshRun) -> None:
    write_model_json(run_dir / SSH_FILE, run)


def needs_ssh_follow(run_dir: Path) -> bool:
    """A run on a server whose result (or end) isn't recorded here yet."""
    run = read_ssh_run(run_dir)
    if run is None:
        return False
    return run.state not in ENDED_STATES or (run.state == "finished" and not run.fetched)


def start_ssh_run(
    server: SshServer,
    config: TrainingConfig,
    on_status: Callable[[str], None] | None = None,
) -> SshRun:
    """Check the server, send it the dataset and start the run there.

    Writes the run's ``config.json`` and ``ssh.json`` into ``config.output_dir``.
    ``on_status`` gets "checking", "hashing", "uploading" and "starting".
    """
    from tunehive.core.sync.remote import file_sha256, remote_training

    status = on_status or (lambda _step: None)
    if not config.dataset_path.is_file():
        raise TunehiveError("dataset.file_not_found")
    if not RUN_ID_PATTERN.fullmatch(config.run_id):
        raise TunehiveError("ssh.invalid_run")
    status("checking")
    check = server.check()
    if config.method == "qlora" and check.info.hardware.device != "cuda":
        raise TunehiveError("ssh.no_gpu", host=server.host)
    status("hashing")
    sha = file_sha256(config.dataset_path)
    training = remote_training(config, sha)
    status("uploading")
    server.call(["upload", config.run_id, sha], stdin=config.dataset_path, timeout=None)
    status("starting")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / CONFIG_FILE).write_text(config.model_dump_json(indent=2), encoding="utf-8")
    job = SshJob(
        actor=config.actor,
        assistant_id=config.assistant_id,
        run_id=config.run_id,
        training=training,
    )
    with tempfile.TemporaryDirectory() as scratch:
        job_file = Path(scratch) / "job.json"
        job_file.write_text(job.model_dump_json(), encoding="utf-8")
        server.call(["start", config.run_id], stdin=job_file)
    run = SshRun(host=server.host, started_at=datetime.now(UTC))
    save_ssh_run(config.output_dir, run)
    return run


def poll_ssh_run(server: SshServer, run_dir: Path, log: EventLog, wait: float = 0.0) -> SshPoll:
    """Store the run's new events in the local log; ``wait`` long-polls on the server.

    A run whose end is already recorded here is not asked about again (its files may
    be gone from the server).
    """
    run = _require(run_dir)
    run_id = run_dir.name
    assistant_id = run_dir.parent.parent.name  # <project>/assistants/<id>/runs/<run>
    poll = SshPoll(run)
    if not needs_ssh_follow(run_dir):
        return poll
    after, terminal_seen, last_step = run.events_after, run.terminal_seen, run.last_step
    status: JobStatus | None = None
    while True:
        text = server.call(
            ["events", run_id, "--after", str(after), "--wait", f"{wait:g}"],
            timeout=COMMAND_TIMEOUT + wait,
        )
        status = None
        for line in text.splitlines():
            if line.startswith(EVENT_PREFIX):
                try:
                    event = parse_event(line[len(EVENT_PREFIX) :])
                except ValidationError:
                    logger.warning("ignored an invalid event from %s (run %s)", server.host, run_id)
                    continue
                if not is_run_event(event, run_id, assistant_id):
                    logger.warning(
                        "ignored a %s event from %s (run %s)", event.type, server.host, run_id
                    )
                    continue
                if event.type in _TERMINAL_TYPES:
                    terminal_seen = True
                if isinstance(event, TrainingProgress):
                    last_step = event.payload.step
                if log.append(event):
                    poll.new.append(event)
            elif line.startswith(STATE_PREFIX):
                try:
                    status = JobStatus.model_validate_json(line[len(STATE_PREFIX) :])
                except ValidationError as exc:
                    raise TunehiveError("ssh.server_error", host=server.host) from exc
        if status is None:
            raise TunehiveError("ssh.server_error", host=server.host)
        after = status.next_after
        if not status.more:
            break
        wait = 0.0
    if status.state in ENDED_STATES and status.state != "finished" and not terminal_seen:
        made_up = _made_up_event(run_dir, status, last_step)
        terminal_seen = True
        if made_up is not None and log.append(made_up):
            poll.new.append(made_up)
    poll.run = run.model_copy(
        update={
            "events_after": after,
            "terminal_seen": terminal_seen,
            "last_step": last_step,
            "state": status.state,
            "error_code": status.error_code,
        }
    )
    if poll.run != run:
        save_ssh_run(run_dir, poll.run)
    return poll


def _made_up_event(run_dir: Path, status: JobStatus, step: int) -> Event | None:
    try:
        config = TrainingConfig.model_validate_json(
            (run_dir / CONFIG_FILE).read_text(encoding="utf-8")
        )
    except (OSError, ValidationError):
        return None
    ids: dict[str, Any] = {
        "actor": config.actor,
        "assistant_id": config.assistant_id,
        "run_id": config.run_id,
    }
    if status.state == "cancelled":
        return TrainingCancelled(**ids, payload=TrainingCancelledPayload(step=step))
    error = status.error_code or "ssh.run_lost"
    return TrainingFailed(**ids, payload=TrainingFailedPayload(error_code=error, step=step))


def fetch_ssh_result(server: SshServer, run_dir: Path) -> Path:
    """Download the finished run's result, check its hash, unpack it here, then remove
    the run's files from the server."""
    from tunehive.core.sync.remote import file_sha256, install_result

    run = _require(run_dir)
    run_id = run_dir.name
    text = server.call(["events", run_id, "--after", str(run.events_after)])
    status = next(
        (
            JobStatus.model_validate_json(line[len(STATE_PREFIX) :])
            for line in text.splitlines()
            if line.startswith(STATE_PREFIX)
        ),
        None,
    )
    if status is None or status.state != "finished" or status.result_sha256 is None:
        raise TunehiveError("job.result_missing")
    with tempfile.TemporaryDirectory(dir=run_dir) as scratch:
        archive = Path(scratch) / "result.zip"
        server.call(["result", run_id], stdout=archive, timeout=None)
        if file_sha256(archive) != status.result_sha256:
            raise TunehiveError("job.result_invalid")
        install_result(archive, run_dir)
    save_ssh_run(run_dir, run.model_copy(update={"fetched": True, "state": "finished"}))
    clean_ssh_run(server, run_id)
    return run_dir


def clean_ssh_run(server: SshServer, run_id: str) -> None:
    """Remove a run's files from the server; a failure only costs disk space there."""
    try:
        server.call(["clean", run_id])
    except TunehiveError as exc:
        logger.warning("could not remove run %s from %s: %s", run_id, server.host, exc.key)


def cancel_ssh_run(server: SshServer, run_dir: Path) -> SshRun:
    run = _require(run_dir)
    server.call(["cancel", run_dir.name])
    updated = run.model_copy(update={"cancel_requested": True})
    save_ssh_run(run_dir, updated)
    return updated


def _require(run_dir: Path) -> SshRun:
    run = read_ssh_run(run_dir)
    if run is None:
        raise TunehiveError("ssh.run_not_found")
    return run


# --- setting up a server -------------------------------------------------------------


def source_root() -> Path | None:
    """The source checkout this Tunehive runs from, if it runs from one."""
    root = Path(tunehive.__file__).resolve().parents[2]
    pyproject = root / "pyproject.toml"
    try:
        if 'name = "tunehive"' in pyproject.read_text(encoding="utf-8"):
            return root
    except OSError:
        pass
    return None


def build_wheel(target: Path) -> Path:
    """Build a wheel of this Tunehive into ``target`` with ``uv build``."""
    root = source_root()
    uv = shutil.which("uv")
    if root is None or uv is None:
        raise TunehiveError("ssh.no_source")
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    done = subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(target), str(root)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **kwargs,
    )
    wheels = sorted(target.glob("tunehive-*.whl"))
    if done.returncode != 0 or len(wheels) != 1:
        logger.warning("uv build failed: %s", done.stderr.strip()[-2000:])
        raise TunehiveError("ssh.build_failed")
    return wheels[0]


def install_uv(server: SshServer) -> None:
    """Install uv on the server with its official installer, for this user only (no
    root). Nothing happens if uv is there already. The server downloads the installer
    from astral.sh, so this runs only when the user asks for it."""
    script = UV_INSTALL_SCRIPT.format(url=UV_INSTALLER_URL, no_downloader=NO_DOWNLOADER)
    result = server.runner.run(server.host, script, timeout=UV_INSTALL_TIMEOUT)
    if result.returncode == SSH_FAILED:
        raise connection_error(server.host, result.stderr)
    if result.returncode == NO_DOWNLOADER:
        raise TunehiveError("ssh.no_downloader", host=server.host)
    if result.returncode != 0:
        logger.warning("installing uv on %s failed: %s", server.host, result.stderr.strip()[-4000:])
        raise TunehiveError("ssh.uv_install_failed", host=server.host)


def install_on_server(
    server: SshServer,
    on_status: Callable[[str], None] | None = None,
    wheel: Path | None = None,
    with_uv: bool = False,
) -> ServerCheck:
    """Install this Tunehive on the server with ``uv tool install``.

    uv must be there, or ``with_uv`` installs it first. ``on_status`` gets "uv",
    "building", "installing" and "checking". The server downloads Tunehive's
    dependencies (PyTorch and others) from PyPI.
    """
    status = on_status or (lambda _step: None)
    if with_uv:
        status("uv")
        install_uv(server)
    with tempfile.TemporaryDirectory() as scratch:
        if wheel is None:
            status("building")
            wheel = build_wheel(Path(scratch))
        if not WHEEL_NAME.fullmatch(wheel.name):
            raise TunehiveError("ssh.build_failed")
        status("installing")
        script = INSTALL_SCRIPT.format(uv_missing=UV_MISSING, dir=INSTALL_DIR, wheel=wheel.name)
        result = server.runner.run(server.host, script, stdin=wheel, timeout=INSTALL_TIMEOUT)
    if result.returncode == SSH_FAILED:
        raise connection_error(server.host, result.stderr)
    if result.returncode == UV_MISSING:
        raise TunehiveError("ssh.uv_missing", host=server.host)
    if result.returncode != 0:
        logger.warning("installing on %s failed: %s", server.host, result.stderr.strip()[-4000:])
        raise TunehiveError("ssh.install_failed", host=server.host)
    status("checking")
    return server.check()
