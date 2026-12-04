"""Adding your own server (reached over SSH) to Studio, like connecting to a team server.

Studio makes its own key, adds the server to ``~/.ssh/config`` and opens a window where
ssh asks for the server's password once. Studio never sees the password; after that
step it checks that the key logs in.
"""

import subprocess

from pydantic import ValidationError
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.errors import TunehiveError
from tunehive.core.ssh.hosts import list_hosts
from tunehive.core.ssh.setup import (
    ServerAddress,
    add_host,
    check_login,
    ensure_key,
    install_key_command,
    open_terminal,
)
from tunehive.studio import text
from tunehive.studio.tasks import run_in_background
from tunehive.studio.widgets import label


def split_address(typed: str) -> tuple[str, str, int | None]:
    """``user@host:port`` as typed for ssh: (user, host, port), parts optional.

    A bare IPv6 address keeps its colons; a port needs the ``[addr]:port`` form there."""
    typed = typed.strip()
    user, _, host = typed.rpartition("@")
    port: int | None = None
    if host.startswith("["):
        inside, _, rest = host[1:].partition("]")
        host = inside
        if rest.startswith(":") and rest[1:].isdigit():
            port = int(rest[1:])
    elif host.count(":") == 1:
        name, _, number = host.partition(":")
        if number.isdigit():
            host, port = name, int(number)
    return user.strip(), host.strip(), port if port is not None and 0 < port < 65536 else None


class ServerDialog(QDialog):
    """After ``exec()`` returns Accepted, ``host`` is the server's name in the SSH config."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.host: str | None = None
        self.server: ServerAddress | None = None
        self.setWindowTitle(self.tr("Connect a server"))
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(
            label(
                self.tr(
                    "Train on your own computer or server over SSH, for example a GPU "
                    "machine or an old laptop with Linux. Studio makes its own key and "
                    "adds the server to your SSH settings. A window opens where you type "
                    "the server's password once: Tunehive never sees it."
                ),
                "Secondary",
                word_wrap=True,
            )
        )
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        self.address = QLineEdit()
        self.address.setPlaceholderText("192.168.1.20")
        self.user = QLineEdit()
        self.user.setPlaceholderText(self.tr("User name on the server"))
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(22)
        self.name = QLineEdit()
        self.name.setPlaceholderText("lab-server")
        rows: list[tuple[str, QWidget]] = [
            (self.tr("Address"), self.address),
            (self.tr("User"), self.user),
            (self.tr("Port"), self.port),
            (self.tr("Name in Studio"), self.name),
        ]
        for row, (title, field) in enumerate(rows):
            grid.addWidget(label(title, "CardLabel"), row, 0)
            grid.addWidget(field, row, 1)
        layout.addLayout(grid)
        self.status = label("", "Secondary", word_wrap=True)
        self.status.hide()
        layout.addWidget(self.status)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton(self.tr("Cancel"))
        self.check_button = QPushButton(self.tr("Check again"))
        self.check_button.hide()
        self.connect_button = QPushButton(self.tr("Connect"))
        self.connect_button.setObjectName("Primary")
        self.connect_button.setDefault(True)
        buttons.addWidget(cancel)
        buttons.addWidget(self.check_button)
        buttons.addWidget(self.connect_button)
        layout.addLayout(buttons)

        cancel.clicked.connect(self.reject)
        self.connect_button.clicked.connect(self.start)
        self.check_button.clicked.connect(self.check)
        self.address.textChanged.connect(self._suggest_name)

    def _suggest_name(self, address: str) -> None:
        if not self.name.isModified():
            host = split_address(address)[1]
            self.name.setText("server-" + host.replace(":", "-") if host else "")

    def start(self) -> None:
        user, host, port = split_address(self.address.text())
        if user:  # "egemen@192.168.1.200" typed as the address, as in ssh
            self.user.setText(user)
        if port is not None:
            self.port.setValue(port)
        self.address.setText(host)
        try:
            server = ServerAddress(
                name=self.name.text(),
                address=host,
                user=self.user.text(),
                port=self.port.value(),
            )
        except ValidationError as exc:
            fields = {str(error["loc"][0]) for error in exc.errors() if error["loc"]}
            self._show(self._invalid(fields), error=True)
            return
        self.server = server
        self._busy(self.tr("Preparing the key…"))

        def prepare() -> bool:
            """Key and config entry; True if the key already logs in."""
            ensure_key()
            if server.name.casefold() not in {h.casefold() for h in list_hosts()}:
                add_host(server)
            try:
                check_login(server.name)
            except TunehiveError as exc:
                if exc.key == "ssh.auth_failed":
                    return False
                raise
            return True

        run_in_background(prepare, self._prepared, self._failed)

    def _prepared(self, logs_in: bool) -> None:
        if logs_in:
            self._connected()
            return
        assert self.server is not None
        server = self.server
        self._busy(
            self.tr(
                "Type the password of %1 on %2 in the window that opened. When it says the "
                "key is installed, the window closes and Studio checks the connection."
            )
            .replace("%1", server.user)
            .replace("%2", server.address)
        )

        def install() -> None:
            window: subprocess.Popen[bytes] = open_terminal(
                install_key_command(server, ensure_key())
            )
            window.wait()
            check_login(server.name)

        run_in_background(install, lambda _none: self._connected(), self._failed)

    def check(self) -> None:
        if self.server is None:
            return
        name = self.server.name
        self._busy(self.tr("Checking…"))
        run_in_background(lambda: check_login(name), lambda _none: self._connected(), self._failed)

    def _invalid(self, fields: set[str]) -> str:
        """Which box to fix, in plain words."""
        if "address" in fields:
            return self.tr("Enter the server's address, for example 192.168.1.200 or lab-pc.local.")
        if "user" in fields:
            return self.tr(
                "Enter your user name on the server (the name you log in with there), "
                "for example egemen. Letters, digits, dots, dashes and underscores only."
            )
        if "name" in fields:
            return self.tr(
                "The name in Studio can use letters, digits, dots, dashes and underscores, "
                "without spaces, for example lab-laptop."
            )
        return text.error_message("ssh.invalid_server")

    def _connected(self) -> None:
        assert self.server is not None
        self.host = self.server.name
        self.accept()

    def _failed(self, exc: Exception) -> None:
        self.connect_button.setEnabled(True)
        self.check_button.setEnabled(True)
        self.check_button.setVisible(self.server is not None)
        self._show(text.exception_message(exc), error=True)

    def _busy(self, message: str) -> None:
        self.connect_button.setEnabled(False)
        self.check_button.setEnabled(False)
        self._show(message, error=False)

    def _show(self, message: str, error: bool) -> None:
        self.status.setObjectName("ErrorText" if error else "Secondary")
        self.status.setStyleSheet("")
        self.status.setText(message)
        self.status.show()
