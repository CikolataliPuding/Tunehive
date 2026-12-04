"""Desktop notifications when a long job ends: training, evaluation, export.

A notification appears only when Studio's window is not the active one (you are
somewhere else while the job runs); the taskbar entry flashes either way. Notifications
carry run IDs and outcomes only, never dataset rows or generated text. They can be
turned off; the choice is saved."""

from dataclasses import dataclass
from typing import Literal

from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtWidgets import QApplication, QSystemTrayIcon, QWidget

from tunehive.studio.logo import logo_icon

NOTIFICATIONS_KEY = "notifications/enabled"
SHOWN_MS = 8000

Kind = Literal["success", "failure", "info"]


@dataclass(frozen=True)
class Notice:
    title: str
    message: str
    kind: Kind


class Notifier(QObject):
    """Shows notices through the system tray; clicking one brings Studio to the front."""

    clicked = Signal()

    def __init__(self, window: QWidget, settings: QSettings) -> None:
        super().__init__(window)
        self.window = window
        self.settings = settings
        self.sent: list[Notice] = []
        """Every notice shown (or that would have been shown without a tray), for tests."""
        self._tray: QSystemTrayIcon | None = None

    @property
    def enabled(self) -> bool:
        return str(self.settings.value(NOTIFICATIONS_KEY, "true")).lower() != "false"

    def set_enabled(self, on: bool) -> None:
        self.settings.setValue(NOTIFICATIONS_KEY, "true" if on else "false")
        if not on and self._tray is not None:
            self._tray.hide()

    def notify(self, title: str, message: str, kind: Kind = "info") -> None:
        if not self.enabled:
            return
        QApplication.alert(self.window)  # flash the taskbar entry until Studio is looked at
        if self.window.isActiveWindow():
            return  # the user is looking at Studio already
        self.sent.append(Notice(title, message, kind))
        tray = self._tray_icon()
        if tray is None:
            return
        icon = {
            "success": QSystemTrayIcon.MessageIcon.Information,
            "failure": QSystemTrayIcon.MessageIcon.Warning,
            "info": QSystemTrayIcon.MessageIcon.Information,
        }[kind]
        tray.show()
        tray.showMessage(title, message, icon, SHOWN_MS)

    def _tray_icon(self) -> QSystemTrayIcon | None:
        if self._tray is None and QSystemTrayIcon.isSystemTrayAvailable():
            self._tray = QSystemTrayIcon(logo_icon(), self)
            self._tray.setToolTip("Tunehive Studio")
            self._tray.messageClicked.connect(self._bring_to_front)
            self._tray.activated.connect(lambda _reason: self._bring_to_front())
        return self._tray

    def _bring_to_front(self) -> None:
        window = self.window
        if window.isMinimized():
            window.showNormal()
        window.raise_()
        window.activateWindow()
        self.clicked.emit()

    def close(self) -> None:
        if self._tray is not None:
            self._tray.hide()
