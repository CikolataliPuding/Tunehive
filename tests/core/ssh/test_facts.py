"""What a server connected over SSH reports about itself."""

from pathlib import Path

import pytest

from tunehive.core.errors import TunehiveError
from tunehive.core.ssh import facts as facts_module
from tunehive.core.ssh.facts import FACTS_SCRIPT, parse_facts, server_facts, tunehive_hosts
from tunehive.core.ssh.transport import SshResult

LAPTOP = """os=Ubuntu 26.04.1 LTS
kernel=Linux 7.0.0-38-generic
cpus=4
cpu_model=AMD A12-9720P RADEON R7
memory_kb=6971252
memory_available_kb=3558056
disk_free_kb=83963748
gpu=
python=3.14.4
uv=
tunehive=
uptime_s=39456
"""


class Runner:
    def __init__(self, code: int, out: str = "", err: str = "") -> None:
        self.code, self.out, self.err = code, out, err
        self.commands: list[str] = []

    def run(
        self,
        host: str,
        command: str,
        *,
        stdin: Path | None = None,
        stdout: Path | None = None,
        timeout: float | None = None,
    ) -> SshResult:
        self.commands.append(command)
        return SshResult(self.code, self.out.encode(), self.err)


def test_a_laptop_without_a_gpu() -> None:
    facts = server_facts("lab-laptop", Runner(0, LAPTOP))
    assert facts.text("os") == "Ubuntu 26.04.1 LTS"
    assert facts.cpus == 4
    assert facts.memory_bytes == 6971252 * 1024
    assert facts.disk_free_bytes == 83963748 * 1024
    assert facts.gpu is None
    assert facts.text("uv") == ""
    assert facts.uptime_seconds == 39456


def test_a_gpu_server() -> None:
    facts = parse_facts("gpu", "gpu=NVIDIA RTX A6000, 49140, 570.86\n")
    assert facts.gpu is not None
    assert facts.gpu.name == "NVIDIA RTX A6000"
    assert facts.gpu.memory_bytes == 49140 * 1024 * 1024
    assert facts.gpu.driver == "570.86"


def test_server_output_is_plain_short_and_known_keys_only() -> None:
    noisy = "Welcome banner\nevil=1\nos=" + "x" * 500 + "\x1b[31m\nos=second\n"
    facts = parse_facts("h", noisy)
    assert set(facts.values) == {"os"}
    assert len(facts.text("os")) == 200
    assert "\x1b" not in facts.text("os")
    assert parse_facts("h", "cpus=four\n").cpus is None


def test_the_script_is_fixed_and_failures_are_plain() -> None:
    runner = Runner(0, LAPTOP)
    server_facts("lab-laptop", runner)
    assert runner.commands == [FACTS_SCRIPT]
    with pytest.raises(TunehiveError) as denied:
        server_facts("lab-laptop", Runner(255, err="Permission denied (publickey)."))
    assert denied.value.key == "ssh.auth_failed"
    with pytest.raises(TunehiveError) as odd:
        server_facts("lab-laptop", Runner(1))
    assert odd.value.key == "ssh.server_error"
    with pytest.raises(TunehiveError):
        server_facts("-oProxyCommand=evil", Runner(0, LAPTOP))


def test_only_servers_studio_added_are_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(facts_module, "ssh_dir", lambda: tmp_path)
    assert tunehive_hosts() == []
    (tmp_path / "config").write_text(
        "Host work\n    HostName work.example\n\n"
        "# Added by Tunehive Studio\nHost lab-laptop\n    HostName 192.168.1.200\n",
        encoding="utf-8",
    )
    assert tunehive_hosts() == ["lab-laptop"]
