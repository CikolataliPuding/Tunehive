"""The installed version and "Check for updates", in System info's This computer tab.

Studio contacts GitHub only when the person presses "Check for updates" (``git fetch``
in the checkout it was installed from). An update installs what was checked, then
Studio starts again.
"""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from tunehive.core.updates import InstallInfo, UpdateCheck
from tunehive.studio import text
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import Card, label

SHOWN_CHANGES = 8


class UpdatesCard(Card):
    check_requested = Signal()
    update_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.info: InstallInfo | None = None
        self.check: UpdateCheck | None = None
        self.body.addWidget(label(self.tr("Tunehive version"), "CardTitle"))
        self.version = label("", "Secondary", word_wrap=True)
        self.body.addWidget(self.version)
        self.result = label("", "Secondary", word_wrap=True)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.result.hide()
        self.body.addWidget(self.result)
        row = QHBoxLayout()
        row.addStretch(1)
        self.check_button = QPushButton(self.tr("Check for updates"))
        row.addWidget(self.check_button)
        self.update_button = QPushButton(self.tr("Update and restart"))
        self.update_button.setObjectName("Primary")
        self.update_button.hide()
        row.addWidget(self.update_button)
        self.body.addLayout(row)
        self.check_button.clicked.connect(self._check)
        self.update_button.clicked.connect(self.update_requested)
        self.set_info(None)

    def set_info(self, info: InstallInfo | None) -> None:
        self.info = info
        if info is None:
            self.version.setText(
                self.tr(
                    "Studio runs from a source folder. Update it there with git pull; "
                    "an installed Studio can update itself here."
                )
            )
            self.check_button.setEnabled(False)
            return
        commit = (info.commit or "")[:7]
        when = text.relative_time(info.installed_at) if info.installed_at else ""
        self.version.setText(
            self.tr("Version %1 · %2 · installed %3")
            .replace("%1", info.version or "?")
            .replace("%2", commit or self.tr("commit unknown"))
            .replace("%3", when or self.tr("at an unknown time"))
        )
        self.check_button.setEnabled(True)

    def _check(self) -> None:
        self.check_button.setEnabled(False)
        self.update_button.hide()
        self._show(self.tr("Checking GitHub for a new version…"), COLORS["text_secondary"])
        self.check_requested.emit()

    def show_check(self, check: UpdateCheck) -> None:
        self.check = check
        self.check_button.setEnabled(True)
        if check.up_to_date:
            self._show(self.tr("Studio is up to date."), COLORS["success"])
            return
        lines = [
            self.tr("A new version is ready: %1 changes.").replace("%1", text.integer(check.behind))
        ]
        for change in check.changes[:SHOWN_CHANGES]:
            lines.append(
                f"• #{change.pull_request} {change.title}"
                if change.pull_request is not None
                else f"• {change.title}"
            )
        if len(check.changes) > SHOWN_CHANGES:
            lines.append(
                self.tr("…and %1 more").replace(
                    "%1", text.integer(len(check.changes) - SHOWN_CHANGES)
                )
            )
        self._show("\n".join(lines), COLORS["text"])
        self.update_button.show()

    def show_error(self, message: str) -> None:
        self.check_button.setEnabled(self.info is not None)
        self.update_button.hide()
        self._show(message, COLORS["danger"])

    def show_updating(self) -> None:
        self.check_button.setEnabled(False)
        self.update_button.setEnabled(False)
        self._show(
            self.tr("Updating: Studio closes now and opens again when it is done."),
            COLORS["text_secondary"],
        )

    def _show(self, message: str, color: str) -> None:
        self.result.setStyleSheet(f"color: {color};")
        self.result.setText(message)
        self.result.show()
