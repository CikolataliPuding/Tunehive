"""Adding a server: a key for Tunehive, a ``Host`` entry in ``~/.ssh/config``, and the key
installed on the server.

Tunehive never sees the server's password. The one step that needs it, putting the
public key into the server's ``~/.ssh/authorized_keys``, runs ``ssh`` in a terminal
window of its own, where the user types the password (and checks the server's host key)
in ssh itself. From then on every connection uses the key, in batch mode.
"""

import logging
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from tunehive.core.errors import TunehiveError
from tunehive.core.ssh.hosts import check_host, list_hosts, ssh_dir
from tunehive.core.ssh.transport import (
    SSH_FAILED,
    OpenSshRunner,
    SshRunner,
    connection_error,
    find_ssh,
)

log = logging.getLogger("tunehive.ssh")

KEY_NAME = "tunehive_ed25519"
"""Tunehive's own key in ``~/.ssh``: other keys of the user stay untouched."""
CONFIG_MARK = "# Added by Tunehive Studio"
LOGIN_TIMEOUT = 30.0
_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_NAME = r"[A-Za-z0-9_][A-Za-z0-9._-]{0,63}"
_ADDRESS = r"[A-Za-z0-9_][A-Za-z0-9._-]{0,252}|\[?[0-9A-Fa-f:]{2,39}\]?"
_PUBLIC_KEY = re.compile(r"^ssh-ed25519 [A-Za-z0-9+/]{68}={0,2}(?: [A-Za-z0-9@._-]{1,100})?$")


class ServerAddress(BaseModel):
    """What the user types to add a server. Every field ends up on an ssh command line or
    in ``~/.ssh/config``, so each is an allow-list pattern."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    name: str = Field(pattern=f"^{_NAME}$")
    """The alias Studio and ``ssh`` use, e.g. ``lab-laptop``."""
    address: str = Field(pattern=f"^(?:{_ADDRESS})$")
    """A host name or an IP address."""
    user: str = Field(pattern=f"^{_NAME}$")
    port: int = Field(default=22, ge=1, le=65535)


def key_path(folder: Path | None = None) -> Path:
    return (folder or ssh_dir()) / KEY_NAME


def ensure_key(folder: Path | None = None) -> str:
    """Tunehive's key pair, made with ``ssh-keygen`` the first time; returns the public
    key line. The private key has no passphrase, so training can run unattended; it is
    readable only by the user, like any OpenSSH key."""
    private = key_path(folder)
    public = private.with_suffix(".pub")
    if not public.is_file():
        private.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        keygen = shutil.which("ssh-keygen") or str(Path(find_ssh()).with_name("ssh-keygen.exe"))
        comment = "tunehive@" + (re.sub(r"[^A-Za-z0-9._-]", "-", platform.node()) or "studio")
        try:
            subprocess.run(
                [keygen, "-q", "-t", "ed25519", "-N", "", "-C", comment[:100], "-f", str(private)],
                check=True,
                capture_output=True,
                timeout=60,
                creationflags=_NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            log.warning("ssh-keygen failed: %s", exc)
            raise TunehiveError("ssh.keygen_failed") from exc
    line = public.read_text(encoding="utf-8").strip()
    if not _PUBLIC_KEY.fullmatch(line):
        raise TunehiveError("ssh.keygen_failed")
    return line


def host_block(server: ServerAddress, private_key: Path) -> str:
    """The ``Host`` entry for ``~/.ssh/config``."""
    key = private_key.as_posix()
    return (
        f"\n{CONFIG_MARK}\n"
        f"Host {server.name}\n"
        f"    HostName {server.address.strip('[]')}\n"
        f"    User {server.user}\n"
        f"    Port {server.port}\n"
        f'    IdentityFile "{key}"\n'
        "    IdentitiesOnly yes\n"
    )


def add_host(server: ServerAddress, folder: Path | None = None) -> None:
    """Append the server to ``~/.ssh/config``; raises ``ssh.name_taken`` if the name is
    already a Host there. The rest of the file is never changed."""
    folder = folder or ssh_dir()
    config = folder / "config"
    if server.name.casefold() in {h.casefold() for h in list_hosts(config)}:
        raise TunehiveError("ssh.name_taken", host=server.name)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with config.open("a", encoding="utf-8", newline="\n") as file:
        file.write(host_block(server, key_path(folder)))
    log.info("added SSH host %s to %s", server.name, config)


def install_key_command(server: ServerAddress, public_key: str) -> list[str]:
    """The ssh command that adds the key to the server's ``authorized_keys`` once.

    It runs in a terminal, so ssh asks for the password and about an unknown host key
    there. ``public_key`` is checked again, since it goes into the remote command line.
    """
    if not _PUBLIC_KEY.fullmatch(public_key):
        raise TunehiveError("ssh.keygen_failed")
    remote = (
        "umask 077 && mkdir -p ~/.ssh && touch ~/.ssh/authorized_keys && "
        f"(grep -qxF '{public_key}' ~/.ssh/authorized_keys || "
        f"echo '{public_key}' >> ~/.ssh/authorized_keys) && echo Tunehive: key installed."
    )
    return [find_ssh(), "-o", "ConnectTimeout=15", "--", server.name, remote]


def open_terminal(command: list[str]) -> subprocess.Popen[bytes]:
    """Run ``command`` in a new terminal window the user can type into.

    On Windows ssh gets a console of its own (no shell in between). Elsewhere the window
    waits for Enter at the end, so the user can read what ssh said. Raises
    ``ssh.no_terminal`` where no terminal program is found.
    """
    if sys.platform == "win32":
        new_console: int = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        return subprocess.Popen(console_command(command), creationflags=new_console)
    shell = " ".join(_sh_quote(part) for part in command)
    script = f"{shell}; printf '\\nPress Enter to close.'; read _"
    if sys.platform == "darwin":
        with tempfile.NamedTemporaryFile("w", suffix=".command", delete=False) as handle:
            handle.write("#!/bin/sh\n" + script + "\n")
        Path(handle.name).chmod(0o700)
        return subprocess.Popen(["open", "-W", "-a", "Terminal", handle.name])
    for terminal, args in (
        ("x-terminal-emulator", ["-e", "sh", "-c", script]),
        ("gnome-terminal", ["--wait", "--", "sh", "-c", script]),
        ("konsole", ["-e", "sh", "-c", script]),
        ("xterm", ["-e", "sh", "-c", script]),
    ):
        found = shutil.which(terminal)
        if found:
            return subprocess.Popen([found, *args])
    raise TunehiveError("ssh.no_terminal")


def console_command(command: list[str]) -> list[str]:
    """``command`` wrapped so its window stays open when it fails (Windows consoles
    close at once). Studio runs under ``pythonw.exe``, which has no console: the
    wrapper runs under the ``python.exe`` next to it."""
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe" and python.with_name("python.exe").is_file():
        python = python.with_name("python.exe")
    return [str(python), "-m", "tunehive.core.ssh.console", *command]


def _sh_quote(part: str) -> str:
    return "'" + part.replace("'", "'\"'\"'") + "'"


def check_login(host: str, runner: SshRunner | None = None) -> None:
    """Log in with the key, in batch mode; raises the plain-language connection error
    (``ssh.auth_failed`` until the key is installed)."""
    result = (runner or OpenSshRunner()).run(check_host(host), "true", timeout=LOGIN_TIMEOUT)
    if result.returncode == SSH_FAILED:
        raise connection_error(host, result.stderr)
    if result.returncode != 0:
        raise TunehiveError("ssh.server_error", host=host)
