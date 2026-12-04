"""Adding a server: key, SSH config entry and the key-install command (no real server)."""

import shutil
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from tunehive.core.errors import TunehiveError
from tunehive.core.ssh import setup
from tunehive.core.ssh.hosts import list_hosts
from tunehive.core.ssh.setup import (
    CONFIG_MARK,
    ServerAddress,
    add_host,
    check_login,
    ensure_key,
    host_block,
    install_key_command,
)
from tunehive.core.ssh.transport import SshResult

KEY = "ssh-ed25519 " + "A" * 68 + " tunehive@studio"
LAPTOP = ServerAddress(name="lab-laptop", address="192.168.1.200", user="egemen")


class Runner:
    def __init__(self, returncode: int, stderr: str = "") -> None:
        self.result = SshResult(returncode=returncode, stdout=b"", stderr=stderr)
        self.calls: list[tuple[str, str]] = []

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
        return self.result


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "-oProxyCommand=x", "address": "h", "user": "u"},
        {"name": "lab", "address": "-oProxyCommand=calc", "user": "u"},
        {"name": "lab", "address": "h", "user": "u;rm -rf ~"},
        {"name": "lab", "address": "h h", "user": "u"},
        {"name": "lab", "address": "h\nHost *", "user": "u"},
        {"name": "lab", "address": "h", "user": "u", "port": 0},
        {"name": "", "address": "h", "user": "u"},
    ],
)
def test_server_details_are_allow_listed(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ServerAddress.model_validate(fields)


def test_addresses_that_are_accepted() -> None:
    for address in ("192.168.1.200", "gpu-01.lab.example", "fe80::1", "[::1]"):
        assert ServerAddress(name="s", address=address, user="u").address == address


def test_the_config_entry_uses_tunehives_own_key(tmp_path: Path) -> None:
    add_host(LAPTOP, tmp_path)
    config = (tmp_path / "config").read_text(encoding="utf-8")
    assert config == host_block(LAPTOP, tmp_path / setup.KEY_NAME)
    assert CONFIG_MARK in config
    assert "HostName 192.168.1.200\n" in config
    assert "User egemen\n" in config
    assert "IdentitiesOnly yes" in config
    assert list_hosts(tmp_path / "config") == ["lab-laptop"]


def test_the_rest_of_the_config_is_kept_and_names_are_unique(tmp_path: Path) -> None:
    existing = "Host gpu\n    HostName 10.0.0.5\n"
    (tmp_path / "config").write_text(existing, encoding="utf-8")
    add_host(LAPTOP, tmp_path)
    config = (tmp_path / "config").read_text(encoding="utf-8")
    assert config.startswith(existing)
    assert list_hosts(tmp_path / "config") == ["gpu", "lab-laptop"]
    with pytest.raises(TunehiveError) as raised:
        add_host(ServerAddress(name="GPU", address="10.0.0.6", user="u"), tmp_path)
    assert raised.value.key == "ssh.name_taken"


def test_the_install_command_adds_the_key_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setup, "find_ssh", lambda: "ssh")
    command = install_key_command(LAPTOP, KEY)
    assert command[:4] == ["ssh", "-o", "ConnectTimeout=15", "--"]
    assert command[4] == "lab-laptop"
    remote = command[5]
    assert f"grep -qxF '{KEY}' ~/.ssh/authorized_keys" in remote
    assert f"echo '{KEY}' >> ~/.ssh/authorized_keys" in remote
    assert remote.startswith("umask 077")


@pytest.mark.parametrize(
    "key",
    [
        "ssh-ed25519 " + "A" * 68 + " x'; rm -rf ~; echo '",
        "ssh-rsa " + "A" * 68,
        KEY + "\n" + KEY,
        "",
    ],
)
def test_the_install_command_refuses_anything_but_one_ed25519_key(
    key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(setup, "find_ssh", lambda: "ssh")
    with pytest.raises(TunehiveError) as raised:
        install_key_command(LAPTOP, key)
    assert raised.value.key == "ssh.keygen_failed"


@pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="needs OpenSSH's ssh-keygen")
def test_the_key_is_made_once(tmp_path: Path) -> None:
    first = ensure_key(tmp_path)
    assert first.startswith("ssh-ed25519 ")
    assert (tmp_path / setup.KEY_NAME).is_file()
    assert ensure_key(tmp_path) == first


def test_check_login_reports_why(monkeypatch: pytest.MonkeyPatch) -> None:
    check_login("lab-laptop", Runner(0))
    denied = Runner(255, "egemen@192.168.1.200: Permission denied (publickey,password).")
    with pytest.raises(TunehiveError) as raised:
        check_login("lab-laptop", denied)
    assert raised.value.key == "ssh.auth_failed"
    assert denied.calls == [("lab-laptop", "true")]
    with pytest.raises(TunehiveError) as raised:
        check_login("-oProxyCommand=calc", Runner(0))
    assert raised.value.key == "ssh.invalid_host"


def test_the_password_window_stays_open_when_ssh_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tunehive.core.ssh import console
    from tunehive.core.ssh.setup import console_command

    wrapped = console_command(["ssh", "--", "lab", "true"])
    assert wrapped[1:] == ["-m", "tunehive.core.ssh.console", "ssh", "--", "lab", "true"]
    assert not wrapped[0].lower().endswith("pythonw.exe")
    assert console.main([sys.executable, "-c", "raise SystemExit(0)"]) == 0
    assert capsys.readouterr().out == ""
    assert console.main([sys.executable, "-c", "raise SystemExit(255)"]) == 255
    assert "did not work (ssh exit code 255)" in capsys.readouterr().out
