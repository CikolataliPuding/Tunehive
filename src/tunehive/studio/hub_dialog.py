"""Connecting Studio to a team server (Hub): its address and the user's token."""

from pydantic import ValidationError
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLineEdit, QPushButton, QVBoxLayout, QWidget

from tunehive.core.sync.client import HubClient
from tunehive.core.sync.connection import HubConnection, forget_connection, save_connection
from tunehive.protocol.hub_api import Me
from tunehive.studio import text
from tunehive.studio.tasks import run_in_background
from tunehive.studio.widgets import label


class HubDialog(QDialog):
    """Checks the address and token with the Hub before saving them.

    After ``exec()``: ``connection`` is the new connection, or None if the user
    disconnected; ``changed`` says whether anything changed at all.
    """

    def __init__(self, current: HubConnection | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.connection = current
        self.changed = False
        self.me: Me | None = None
        self.setWindowTitle(self.tr("Team server"))
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(
            label(
                self.tr(
                    "Connect to your organization's Tunehive Hub to share activity and "
                    "training progress with your team. Only metadata is shared: never "
                    "datasets, prompts, answers or file paths."
                ),
                "Secondary",
                word_wrap=True,
            )
        )
        layout.addWidget(label(self.tr("Address"), "CardLabel"))
        self.url = QLineEdit(current.url if current else "")
        self.url.setPlaceholderText("http://hub.example:8765")
        layout.addWidget(self.url)
        layout.addWidget(label(self.tr("Token"), "CardLabel"))
        self.token = QLineEdit()
        self.token.setEchoMode(QLineEdit.EchoMode.Password)
        self.token.setPlaceholderText(
            self.tr("Saved (%1)").replace("%1", current.masked_token())
            if current
            else self.tr("From your Hub admin")
        )
        layout.addWidget(self.token)
        self.status = label("", "Secondary", word_wrap=True)
        self.status.hide()
        layout.addWidget(self.status)

        buttons = QHBoxLayout()
        self.disconnect_button = QPushButton(self.tr("Disconnect"))
        self.disconnect_button.setObjectName("Danger")
        self.disconnect_button.setVisible(current is not None)
        buttons.addWidget(self.disconnect_button)
        buttons.addStretch(1)
        cancel = QPushButton(self.tr("Cancel"))
        self.connect_button = QPushButton(self.tr("Connect"))
        self.connect_button.setObjectName("Primary")
        self.connect_button.setDefault(True)
        buttons.addWidget(cancel)
        buttons.addWidget(self.connect_button)
        layout.addLayout(buttons)

        cancel.clicked.connect(self.reject)
        self.connect_button.clicked.connect(self.try_connect)
        self.disconnect_button.clicked.connect(self._disconnect)

    def try_connect(self) -> None:
        token = self.token.text().strip() or (self.connection.token if self.connection else "")
        try:
            candidate = HubConnection(url=self.url.text(), token=token)
        except ValidationError:
            self._show(
                self.tr("Enter an address starting with http:// or https://, and a token."),
                error=True,
            )
            return
        self._show(self.tr("Checking…"), error=False)
        self.connect_button.setEnabled(False)

        def check() -> Me:
            with HubClient(candidate) as client:
                return client.me()

        run_in_background(check, lambda me: self._connected(candidate, me), self._failed)

    def _connected(self, candidate: HubConnection, me: Me) -> None:
        save_connection(candidate)
        self.connection = candidate
        self.changed = True
        self.me = me
        self.accept()

    def _failed(self, exc: Exception) -> None:
        self.connect_button.setEnabled(True)
        self._show(text.exception_message(exc), error=True)

    def _disconnect(self) -> None:
        forget_connection()
        self.connection = None
        self.changed = True
        self.accept()

    def _show(self, message: str, error: bool) -> None:
        self.status.setObjectName("ErrorText" if error else "Secondary")
        self.status.setStyleSheet("")
        self.status.setText(message)
        self.status.show()
