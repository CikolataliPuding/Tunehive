"""What Studio/the CLI and ``tunehive-worker ssh`` on the server exchange.

Commands answer on stdout with prefixed lines (like job subprocesses do): events,
then one state line; a refused request gives one error line (a message key) and
exit code :data:`EXIT_REFUSED`. The dataset goes up on stdin and the result archive
comes back on stdout, both hash-checked. Paths on the server are chosen by the
server from the run ID; the client never sends one.
"""

import hashlib
import re
from functools import cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from tunehive.core.models.hardware import HardwareInfo
from tunehive.protocol.events import Id, MessageKey
from tunehive.protocol.jobs import RemoteTraining, Sha256

SSH_PROTOCOL = 1
"""Bumped when the commands or these schemas change incompatibly."""

STATE_PREFIX = "@@tunehive-state "
ERROR_PREFIX = "@@tunehive-error "
EXIT_REFUSED = 3
MAX_EVENTS_PER_ANSWER = 2000
MAX_WAIT_SECONDS = 60.0

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")
"""Run IDs that are safe as a folder name on the server."""

ServerState = Literal["running", "finished", "failed", "cancelled", "lost"]
ENDED_STATES: frozenset[str] = frozenset({"finished", "failed", "cancelled", "lost"})


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ServerInfo(_Model):
    """What ``tunehive-worker ssh probe`` reports about the server."""

    protocol: int
    tunehive_version: Annotated[str, Field(max_length=64)]
    build: Annotated[str, Field(max_length=64)]
    """Fingerprint of the code the server runs (see :func:`build_fingerprint`)."""
    platform: Annotated[str, Field(max_length=32)]
    hardware: HardwareInfo
    free_disk_bytes: Annotated[int, Field(ge=0)] | None = None


class SshJob(_Model):
    """A run to train, as ``start`` receives it. Settings only, no paths."""

    format_version: Literal[1] = 1
    actor: Id
    assistant_id: Id
    run_id: Id
    training: RemoteTraining


class ServerResult(_Model):
    """How the run ended on the server (``result.json`` in the job's folder)."""

    status: Literal["finished", "failed", "cancelled"]
    error_code: MessageKey | None = None
    result_sha256: Sha256 | None = None
    result_size: Annotated[int, Field(ge=0)] | None = None


class JobStatus(_Model):
    """The state line that ends an ``events`` answer."""

    state: ServerState
    error_code: MessageKey | None = None
    next_after: Annotated[int, Field(ge=0)]
    """How many events the client has after this answer."""
    more: bool = False
    """More events are waiting: ask again right away."""
    result_sha256: Sha256 | None = None
    result_size: Annotated[int, Field(ge=0)] | None = None


class Refusal(_Model):
    key: MessageKey
    params: dict[str, Annotated[str, Field(max_length=200)]] = Field(default_factory=dict)


SERVER_PACKAGES = ("core", "protocol", "worker")
"""The parts of Tunehive that run on the server."""


@cache
def build_fingerprint() -> str:
    """A short hash of the server-side Python sources of this installation.

    Two installations with the same version but different code (a developer's
    checkout) get different fingerprints, so Studio can suggest updating the server.
    """
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for package in SERVER_PACKAGES:
        for path in sorted((root / package).rglob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(b"\0")
            digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
            digest.update(b"\0")
    return digest.hexdigest()[:16]
