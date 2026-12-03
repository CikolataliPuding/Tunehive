"""SSH hosts: the ones in ``~/.ssh/config``, and which host names are accepted.

A host is passed to ``ssh`` as its destination argument, so it must never look like
an option: only an alias or ``user@host`` made of letters, digits, ``.``, ``_`` and
``-`` (no leading ``-``) is accepted.
"""

import glob
import re
from pathlib import Path

from tunehive.core.errors import TunehiveError

HOST_PATTERN = re.compile(
    r"^(?:[A-Za-z0-9_][A-Za-z0-9._-]{0,63}@)?[A-Za-z0-9_][A-Za-z0-9._-]{0,252}$"
)
MAX_INCLUDE_DEPTH = 8


def check_host(host: str) -> str:
    """The host, stripped; raises ``ssh.invalid_host`` if it can't be used safely."""
    host = host.strip()
    if not HOST_PATTERN.fullmatch(host):
        raise TunehiveError("ssh.invalid_host")
    return host


def ssh_dir() -> Path:
    return Path.home() / ".ssh"


def list_hosts(config: Path | None = None) -> list[str]:
    """Host aliases from an OpenSSH client config, in file order, without patterns.

    Follows ``Include`` lines (relative to ``~/.ssh``). Entries with wildcards or
    negations (``*``, ``?``, ``!``) and names that :func:`check_host` would refuse
    are left out. A missing or unreadable file gives no hosts.
    """
    hosts: list[str] = []
    _read_config(config or ssh_dir() / "config", hosts, set(), 0)
    return hosts


def _read_config(path: Path, hosts: list[str], seen: set[Path], depth: int) -> None:
    if depth > MAX_INCLUDE_DEPTH:
        return
    try:
        resolved = path.resolve()
        if resolved in seen:
            return
        seen.add(resolved)
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    for line in lines:
        keyword, values = _split(line)
        if keyword == "host":
            for name in values:
                if any(c in name for c in "*?!") or not HOST_PATTERN.fullmatch(name):
                    continue
                if name not in hosts:
                    hosts.append(name)
        elif keyword == "include":
            for pattern in values:
                expanded = Path(pattern).expanduser()
                if not expanded.is_absolute():
                    expanded = ssh_dir() / expanded
                for match in sorted(glob.glob(str(expanded))):
                    _read_config(Path(match), hosts, seen, depth + 1)


def _split(line: str) -> tuple[str, list[str]]:
    """``Keyword value...`` or ``Keyword=value``; comments and blank lines give ``""``."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return "", []
    match = re.match(r"^([A-Za-z]+)\s*(?:=\s*|\s+)(.*)$", stripped)
    if match is None:
        return "", []
    values: list[str] = []
    # Double quotes group words; backslashes stay as they are (Windows paths).
    for quoted, plain in re.findall(r'"([^"]*)"|(\S+)', match.group(2)):
        if plain.startswith("#"):
            break
        values.append(quoted or plain)
    return match.group(1).lower(), values
