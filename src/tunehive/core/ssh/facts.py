"""What a server connected over SSH is: system, CPU, memory, disk, GPU, Python, uv and
Tunehive. One short, fixed shell script read in batch mode with the user's key; it
needs nothing installed on the server.

The values come from another machine, so they are parsed as plain text: unknown keys
are dropped, values are cut short, and callers show them as plain text only.
"""

import logging
from dataclasses import dataclass, field
from itertools import pairwise

from tunehive.core.errors import TunehiveError
from tunehive.core.ssh.hosts import check_host, ssh_dir
from tunehive.core.ssh.setup import CONFIG_MARK
from tunehive.core.ssh.transport import SSH_FAILED, OpenSshRunner, SshRunner, connection_error

log = logging.getLogger("tunehive.ssh")

FACTS_TIMEOUT = 30.0
MAX_VALUE = 200

FACTS_SCRIPT = r"""
export PATH="$HOME/.local/bin:$PATH"
echo "os=$( (. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME") || uname -s)"
echo "kernel=$(uname -sr)"
echo "cpus=$(nproc 2>/dev/null)"
echo "cpu_model=$(awk -F': ' '/model name/{print $2; exit}' /proc/cpuinfo 2>/dev/null)"
echo "memory_kb=$(awk '/MemTotal/{print $2}' /proc/meminfo 2>/dev/null)"
echo "memory_available_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo 2>/dev/null)"
echo "disk_free_kb=$(df -Pk "$HOME" 2>/dev/null | awk 'NR==2{print $4}')"
echo "gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader,nounits 2>/dev/null | head -n 1)"
echo "python=$(python3 --version 2>/dev/null | cut -d' ' -f2)"
echo "uv=$(uv --version 2>/dev/null | cut -d' ' -f2)"
echo "tunehive=$(uv tool list 2>/dev/null | awk '$1=="tunehive"{print $2; exit}')"
echo "uptime_s=$(cut -d. -f1 /proc/uptime 2>/dev/null)"
""".strip()

KEYS = (
    "os",
    "kernel",
    "cpus",
    "cpu_model",
    "memory_kb",
    "memory_available_kb",
    "disk_free_kb",
    "gpu",
    "python",
    "uv",
    "tunehive",
    "uptime_s",
)


@dataclass(frozen=True)
class GpuFacts:
    name: str
    memory_bytes: int | None
    driver: str


@dataclass(frozen=True)
class ServerFacts:
    host: str
    values: dict[str, str] = field(default_factory=dict)

    def text(self, key: str) -> str:
        return self.values.get(key, "")

    def _kilobytes(self, key: str) -> int | None:
        value = self.values.get(key, "")
        return int(value) * 1024 if value.isdigit() else None

    @property
    def cpus(self) -> int | None:
        value = self.values.get("cpus", "")
        return int(value) if value.isdigit() else None

    @property
    def memory_bytes(self) -> int | None:
        return self._kilobytes("memory_kb")

    @property
    def memory_available_bytes(self) -> int | None:
        return self._kilobytes("memory_available_kb")

    @property
    def disk_free_bytes(self) -> int | None:
        return self._kilobytes("disk_free_kb")

    @property
    def uptime_seconds(self) -> int | None:
        value = self.values.get("uptime_s", "")
        return int(value) if value.isdigit() else None

    @property
    def gpu(self) -> GpuFacts | None:
        parts = [p.strip() for p in self.values.get("gpu", "").split(",")]
        if not parts or not parts[0]:
            return None
        memory = parts[1] if len(parts) > 1 else ""
        return GpuFacts(
            name=parts[0],
            memory_bytes=int(memory) * 1024 * 1024 if memory.isdigit() else None,
            driver=parts[2] if len(parts) > 2 else "",
        )


def parse_facts(host: str, output: str) -> ServerFacts:
    """``key=value`` lines; anything else, and keys we did not ask for, is ignored."""
    values: dict[str, str] = {}
    for line in output.splitlines():
        key, sep, value = line.partition("=")
        if sep and key in KEYS and key not in values:
            cleaned = "".join(c for c in value.strip() if c.isprintable())[:MAX_VALUE]
            if cleaned:
                values[key] = cleaned
    return ServerFacts(host=host, values=values)


def server_facts(host: str, runner: SshRunner | None = None) -> ServerFacts:
    """Read the server's facts; raises the plain-language connection error."""
    result = (runner or OpenSshRunner()).run(check_host(host), FACTS_SCRIPT, timeout=FACTS_TIMEOUT)
    if result.returncode == SSH_FAILED:
        raise connection_error(host, result.stderr)
    if result.returncode != 0:
        log.warning("reading facts of %s exited with %d", host, result.returncode)
        raise TunehiveError("ssh.server_error", host=host)
    return parse_facts(host, result.stdout.decode("utf-8", errors="replace"))


def tunehive_hosts() -> list[str]:
    """The servers Studio added to ``~/.ssh/config`` (the user's other hosts are theirs)."""
    config = ssh_dir() / "config"
    try:
        lines = config.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    hosts: list[str] = []
    for before, line in pairwise(lines):
        words = line.split()
        if before.strip() == CONFIG_MARK and len(words) == 2 and words[0].lower() == "host":
            hosts.append(words[1])
    return hosts
