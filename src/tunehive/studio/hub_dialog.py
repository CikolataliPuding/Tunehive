"""Connecting Studio to a team server (Hub): its address and the user's token, and for
an ``https://`` Hub with the organization's own certificates, its CA certificate."""

from pathlib import Path

from pydantic import ValidationError
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.sync.client import HubClient
from tunehive.core.sync.connection import (
    HubConnection,
    ca_context,
    forget_connection,
    install_ca_bundle,
    save_connection,
)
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
        layout.addWidget(label(self.tr("CA certificate (optional)"), "CardLabel"))
        ca_row = QHBoxLayout()
        self.ca_bundle = QLineEdit((current.ca_bundle or "") if current else "")
        self.ca_bundle.setPlaceholderText(
            self.tr("Only if your Hub admin gave you one (a .pem file)")
        )
        choose_ca = QPushButton(self.tr("Choose…"))
        ca_row.addWidget(self.ca_bundle, 1)
        ca_row.addWidget(choose_ca)
        layout.addLayout(ca_row)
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

        choose_ca.clicked.connect(self._choose_ca)
        cancel.clicked.connect(self.reject)
        self.connect_button.clicked.connect(self.try_connect)
        self.disconnect_button.clicked.connect(self._disconnect)

    def _choose_ca(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, self.tr("CA certificate"), "", self.tr("Certificates (*.pem *.crt *.cer)")
        )
        if path:
            self.ca_bundle.setText(path)

    def try_connect(self) -> None:
        token = self.token.text().strip() or (self.connection.token if self.connection else "")
        ca_text = self.ca_bundle.text().strip()
        ca = str(Path(ca_text).resolve()) if ca_text else None
        try:
            candidate = HubConnection(url=self.url.text(), token=token, ca_bundle=ca)
        except ValidationError:
            self._show(
                self.tr("Enter an address starting with http:// or https://, and a token."),
                error=True,
            )
            return
        self._show(self.tr("Checking…"), error=False)
        self.connect_button.setEnabled(False)

        def check() -> tuple[HubConnection, Me]:
            if candidate.ca_bundle is not None:
                ca_context(Path(candidate.ca_bundle))  # a plain message if it can't be used
            with HubClient(candidate) as client:
                me = client.me()
            if candidate.ca_bundle is None:
                return candidate, me
            # Kept next to the token, never in a project: copy it into the Tunehive home.
            installed = install_ca_bundle(Path(candidate.ca_bundle))
            return candidate.model_copy(update={"ca_bundle": str(installed)}), me

        run_in_background(check, lambda result: self._connected(*result), self._failed)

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
