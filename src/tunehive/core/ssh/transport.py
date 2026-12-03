"""Running commands on a server with the OpenSSH client.

``ssh`` runs in batch mode: it uses the user's keys, agent and ``~/.ssh/config``, and
fails instead of asking for a password or accepting an unknown host key. Tunehive
never stores or sees a password. Tests replace :class:`OpenSshRunner` with a fake
that implements :class:`SshRunner`.
"""

import logging
import shutil
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from tunehive.core.errors import TunehiveError

log = logging.getLogger("tunehive.ssh")

SSH_OPTIONS = (
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=15",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=4",
)
SSH_FAILED = 255
"""ssh's own exit code when the connection (not the remote command) failed."""
COMMAND_NOT_FOUND = 127


@dataclass(frozen=True)
class SshResult:
    returncode: int
    stdout: bytes
    """Empty when stdout went to a file."""
    stderr: str


class SshRunner(Protocol):
    def run(
        self,
        host: str,
        command: str,
        *,
        stdin: Path | None = None,
        stdout: Path | None = None,
        timeout: float | None = None,
    ) -> SshResult:
        """Run a shell command line on ``host``; ``stdin``/``stdout`` are local files."""
        ...


def find_ssh() -> str:
    """The OpenSSH client; raises ``ssh.not_installed`` if there is none."""
    found = shutil.which("ssh")
    if found is None and sys.platform == "win32":
        candidate = Path(r"C:\Windows\System32\OpenSSH\ssh.exe")
        found = str(candidate) if candidate.is_file() else None
    if found is None:
        raise TunehiveError("ssh.not_installed")
    return found


class OpenSshRunner:
    def __init__(self, executable: str | None = None) -> None:
        self._executable = executable

    def run(
        self,
        host: str,
        command: str,
        *,
        stdin: Path | None = None,
        stdout: Path | None = None,
        timeout: float | None = None,
    ) -> SshResult:
        executable = self._executable or find_ssh()
        args = [executable, *SSH_OPTIONS, "--", host, command]
        kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # no console from Studio
        with ExitStack() as files:
            source: Any = files.enter_context(stdin.open("rb")) if stdin else subprocess.DEVNULL
            sink: Any = files.enter_context(stdout.open("wb")) if stdout else subprocess.PIPE
            try:
                done = subprocess.run(
                    args,
                    stdin=source,
                    stdout=sink,
                    stderr=subprocess.PIPE,
                    timeout=timeout,
                    check=False,
                    **kwargs,
                )
            except subprocess.TimeoutExpired as exc:
                raise TunehiveError("ssh.timeout", host=host) from exc
            except OSError as exc:
                raise TunehiveError("ssh.not_installed") from exc
        return SshResult(
            returncode=done.returncode,
            stdout=done.stdout or b"",
            stderr=(done.stderr or b"").decode("utf-8", errors="replace"),
        )


def connection_error(host: str, stderr: str) -> TunehiveError:
    """A plain-language error for ssh's own failure (exit code 255)."""
    text = stderr.lower()
    log.warning("ssh to %s failed: %s", host, stderr.strip()[-500:])
    if "host key verification failed" in text or "remote host identification has changed" in text:
        return TunehiveError("ssh.host_key", host=host)
    if "permission denied" in text or "too many authentication failures" in text:
        return TunehiveError("ssh.auth_failed", host=host)
    if (
        "could not resolve hostname" in text
        or "name or service not known" in text
        or "no such host" in text
    ):
        return TunehiveError("ssh.unknown_host", host=host)
    return TunehiveError("ssh.unreachable", host=host)
