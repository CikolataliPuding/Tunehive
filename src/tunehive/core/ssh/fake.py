"""An in-process stand-in for ``ssh``, for tests: no network, no real server.

:class:`FakeSsh` implements :class:`~tunehive.core.ssh.transport.SshRunner`. It runs
``tunehive-worker ssh`` commands with :func:`tunehive.core.ssh.agent.main` against a
folder that plays the server's ``~/.tunehive``, and answers the setup script like a
server with uv would. Tests can make the connection fail or the server lack Tunehive.
"""

import shlex
from io import BytesIO
from pathlib import Path

from tunehive.core.ssh.agent import JOBS_DIR, Spawn
from tunehive.core.ssh.agent import main as agent_main
from tunehive.core.ssh.client import (
    NO_DOWNLOADER,
    REMOTE_COMMAND,
    UV_INSTALLER_URL,
    UV_MISSING,
)
from tunehive.core.ssh.transport import COMMAND_NOT_FOUND, SshResult


class FakeSsh:
    def __init__(
        self, home: Path, models_dir: Path | None = None, spawn: Spawn | None = None
    ) -> None:
        self.home = home
        self.root = home / JOBS_DIR
        self.models_dir = models_dir
        self.spawned: list[list[str]] = []
        self.spawn: Spawn = spawn or (lambda args, _log: self.spawned.append(args))
        self.calls: list[tuple[str, str]] = []
        self.failure: SshResult | None = None
        """Answer every command with this (for example ssh's exit code 255)."""
        self.installed = True
        self.has_uv = True
        self.has_downloader = True
        """curl or wget, to fetch uv's installer."""
        self.wheels: list[str] = []

    def run(
        self,
        host: str,
        command: str,
        *,
        stdin: Path | None = None,
        stdout: Path | None = None,
        timeout: float | None = None,
    ) -> SshResult:
        self.calls.append((host, command))
        if self.failure is not None:
            return self.failure
        if command.startswith(REMOTE_COMMAND + " "):
            if not self.installed:
                return SshResult(COMMAND_NOT_FOUND, b"", "sh: 1: tunehive-worker: not found\n")
            argv = shlex.split(command[len(REMOTE_COMMAND) + 1 :])
            source = BytesIO(stdin.read_bytes() if stdin is not None else b"")
            out = BytesIO()
            code = agent_main(
                argv, source, out, root=self.root, models_dir=self.models_dir, spawn=self.spawn
            )
            if stdout is not None:
                stdout.write_bytes(out.getvalue())
                return SshResult(code, b"", "")
            return SshResult(code, out.getvalue(), "")
        if UV_INSTALLER_URL in command:
            if not self.has_downloader:
                return SshResult(NO_DOWNLOADER, b"", "")
            self.has_uv = True
            return SshResult(0, b"uv 0.9.0\n", "")
        if "uv tool install" in command:
            if not self.has_uv:
                return SshResult(UV_MISSING, b"", "")
            assert stdin is not None
            self.wheels.append(stdin.name)
            self.installed = True
            return SshResult(0, b"", "")
        return SshResult(COMMAND_NOT_FOUND, b"", "sh: not found\n")
