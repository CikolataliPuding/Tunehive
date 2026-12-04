"""The "Connect a server" dialog, with the SSH steps replaced (no server, no window)."""

from collections.abc import Iterator

import pytest
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.errors import TunehiveError
from tunehive.core.ssh.setup import ServerAddress
from tunehive.studio import server_dialog
from tunehive.studio.i18n import install_language
from tunehive.studio.server_dialog import ServerDialog


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


class FakeSteps:
    """Stands in for the key, the SSH config, the terminal window and the login check."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, key_installed: bool) -> None:
        self.hosts: list[str] = []
        self.key_installed = key_installed
        self.windows: list[list[str]] = []
        monkeypatch.setattr(server_dialog, "ensure_key", lambda: "ssh-ed25519 KEY")
        monkeypatch.setattr(server_dialog, "list_hosts", lambda: list(self.hosts))
        monkeypatch.setattr(server_dialog, "add_host", self.add_host)
        monkeypatch.setattr(server_dialog, "check_login", self.check_login)
        monkeypatch.setattr(server_dialog, "install_key_command", lambda s, k: ["ssh", s.name])
        monkeypatch.setattr(server_dialog, "open_terminal", self.open_terminal)

    def add_host(self, server: ServerAddress) -> None:
        self.hosts.append(server.name)

    def check_login(self, host: str) -> None:
        if not self.key_installed:
            raise TunehiveError("ssh.auth_failed", host=host)

    def open_terminal(self, command: list[str]) -> "FakeWindow":
        self.windows.append(command)
        self.key_installed = True  # the user typed the password in the window
        return FakeWindow()


class FakeWindow:
    def wait(self) -> int:
        return 0


def fill(dialog: ServerDialog, address: str = "192.168.1.200", user: str = "egemen") -> None:
    dialog.address.setText(address)
    dialog.user.setText(user)


def test_the_name_is_suggested_from_the_address(qtbot: QtBot) -> None:
    dialog = ServerDialog()
    qtbot.addWidget(dialog)
    fill(dialog)
    assert dialog.name.text() == "server-192.168.1.200"


def test_bad_details_are_explained(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    steps = FakeSteps(monkeypatch, key_installed=False)
    dialog = ServerDialog()
    qtbot.addWidget(dialog)
    fill(dialog, user="egemen; rm -rf ~")
    dialog.start()
    assert "user name on the server" in dialog.status.text()
    assert steps.hosts == []


def test_the_password_window_installs_the_key(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = FakeSteps(monkeypatch, key_installed=False)
    dialog = ServerDialog()
    qtbot.addWidget(dialog)
    fill(dialog)
    dialog.name.setText("lab-laptop")
    with qtbot.waitSignal(dialog.accepted, timeout=10_000):
        dialog.start()
    assert dialog.host == "lab-laptop"
    assert steps.hosts == ["lab-laptop"]
    assert steps.windows == [["ssh", "lab-laptop"]]


def test_a_key_that_already_works_needs_no_window(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = FakeSteps(monkeypatch, key_installed=True)
    steps.hosts = ["lab-laptop"]  # added before: not added twice
    dialog = ServerDialog()
    qtbot.addWidget(dialog)
    fill(dialog)
    dialog.name.setText("lab-laptop")
    with qtbot.waitSignal(dialog.accepted, timeout=10_000):
        dialog.start()
    assert steps.hosts == ["lab-laptop"]
    assert steps.windows == []


def test_a_failed_login_can_be_checked_again(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    steps = FakeSteps(monkeypatch, key_installed=False)

    def wrong_password(command: list[str]) -> FakeWindow:
        steps.windows.append(command)
        return FakeWindow()  # the key did not get installed

    monkeypatch.setattr(server_dialog, "open_terminal", wrong_password)
    dialog = ServerDialog()
    qtbot.addWidget(dialog)
    fill(dialog)
    dialog.start()
    qtbot.waitUntil(lambda: not dialog.check_button.isHidden(), timeout=10_000)
    assert "did not accept the login" in dialog.status.text()

    steps.key_installed = True
    with qtbot.waitSignal(dialog.accepted, timeout=10_000):
        dialog.check()


def test_user_at_address_as_typed_for_ssh(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    assert server_dialog.split_address(" egemen@192.168.1.200:2222 ") == (
        "egemen",
        "192.168.1.200",
        2222,
    )
    assert server_dialog.split_address("lab-pc.local") == ("", "lab-pc.local", None)
    assert server_dialog.split_address("fe80::1") == ("", "fe80::1", None)
    assert server_dialog.split_address("u@[fe80::1]:22") == ("u", "fe80::1", 22)
    steps = FakeSteps(monkeypatch, key_installed=True)
    dialog = ServerDialog()
    qtbot.addWidget(dialog)
    dialog.address.setText("egemen@192.168.1.200")
    assert dialog.name.text() == "server-192.168.1.200"
    dialog.start()
    qtbot.waitUntil(lambda: dialog.host is not None, timeout=5000)
    assert dialog.user.text() == "egemen"
    assert dialog.address.text() == "192.168.1.200"
    assert steps.hosts == ["server-192.168.1.200"]


def test_the_box_to_fix_is_named(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeSteps(monkeypatch, key_installed=True)
    dialog = ServerDialog()
    qtbot.addWidget(dialog)
    fill(dialog, user="")
    dialog.start()
    assert "user name on the server" in dialog.status.text()
    fill(dialog, address="bad address!")
    dialog.start()
    assert "server's address" in dialog.status.text()
    fill(dialog)
    dialog.name.setText("lab laptop")
    dialog.start()
    assert "without spaces" in dialog.status.text()
