"""The profile behind the avatar in the top bar: your display name and avatar color.

The display name is what teammates see; it can change at any time and is never used
as identity (events carry the user ID). It is saved in the user's Tunehive home folder
and, when Studio is connected to a team server, on the Hub too. The avatar color is a
preference of this Studio only.
"""

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.identity import LocalIdentity
from tunehive.protocol.registry import Role
from tunehive.studio import text
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import label

AVATAR_COLORS: tuple[str, ...] = ("amber", "teal", "blue", "violet", "rose", "green")
"""The avatar colors to choose from; each has a background and a text color in both
themes (``avatar_<name>`` and ``on_avatar_<name>``, amber is ``avatar``)."""
DEFAULT_AVATAR_COLOR = "amber"
MAX_NAME = 64


def initials(name: str) -> str:
    parts = [p for p in name.replace("_", " ").split() if p]
    letters = "".join(p[0] for p in parts[:2]) or "?"
    return letters.upper()


def avatar_colors(color: str) -> tuple[str, str]:
    """The background and text color of an avatar color in the active theme."""
    if color not in AVATAR_COLORS or color == DEFAULT_AVATAR_COLOR:
        return COLORS["avatar"], COLORS["on_avatar"]
    return COLORS[f"avatar_{color}"], COLORS[f"on_avatar_{color}"]


def avatar_style(color: str, size: int) -> str:
    background, foreground = avatar_colors(color)
    return (
        f"background: {background}; color: {foreground}; border-radius: {size // 2}px;"
        " border: none; padding: 0; font-weight: 600;"
    )


class ProfileDialog(QDialog):
    saved = Signal(str, str)
    """The new display name and avatar color."""

    def __init__(
        self,
        identity: LocalIdentity,
        color: str,
        hub: str | None,
        role: Role | None,
        parent: QWidget | None = None,
    ) -> None:
        """``hub``: the team server's address when connected (None: not connected);
        ``role``: your role there, when known."""
        super().__init__(parent)
        self.identity = identity
        self.color = color if color in AVATAR_COLORS else DEFAULT_AVATAR_COLOR
        self.setWindowTitle(self.tr("Your profile"))
        self.setMinimumWidth(440)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        top = QHBoxLayout()
        self.preview = label("", "Avatar")
        self.preview.setFixedSize(56, 56)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top.addWidget(self.preview)
        names = QVBoxLayout()
        names.setSpacing(2)
        self.heading = label(identity.display_name, "CardTitle")
        names.addWidget(self.heading)
        self.user_id = label(self.tr("Your ID: %1").replace("%1", identity.user_id), "Secondary")
        names.addWidget(self.user_id)
        top.addLayout(names, 1)
        layout.addLayout(top)

        layout.addWidget(label(self.tr("Display name"), "CardLabel"))
        self.name = QLineEdit(identity.display_name)
        self.name.setMaxLength(MAX_NAME)
        layout.addWidget(self.name)
        layout.addWidget(
            label(
                self.tr(
                    "What your teammates see. You can change it at any time: activity is "
                    "recorded under your ID, not your name."
                ),
                "Secondary",
                word_wrap=True,
            )
        )

        layout.addWidget(label(self.tr("Avatar color"), "CardLabel"))
        swatches = QHBoxLayout()
        self.swatches = QButtonGroup(self)
        self.swatches.setExclusive(True)
        for name in AVATAR_COLORS:
            swatch = QPushButton()
            swatch.setCheckable(True)
            swatch.setFixedSize(30, 30)
            swatch.setProperty("avatar_color", name)
            swatch.setToolTip(self.color_names()[name])
            swatch.setAccessibleName(self.color_names()[name])
            swatch.setChecked(name == self.color)
            self.swatches.addButton(swatch)
            swatches.addWidget(swatch)
        swatches.addStretch(1)
        layout.addLayout(swatches)

        layout.addWidget(label(self.tr("Team server"), "CardLabel"))
        if hub is None:
            server = self.tr("Not connected. Your name stays on this computer.")
        elif role is None:
            server = self.tr("Connected to %1. Your name is updated there too.").replace("%1", hub)
        else:
            server = (
                self.tr("Connected to %1 as %2. Your name is updated there too.")
                .replace("%1", hub)
                .replace("%2", text.role_name(role))
            )
        self.server = label(server, "Secondary", word_wrap=True)
        layout.addWidget(self.server)

        self.status = label("", "ErrorText", word_wrap=True)
        self.status.hide()
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton(self.tr("Cancel"))
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.save = QPushButton(self.tr("Save"))
        self.save.setObjectName("Primary")
        self.save.setDefault(True)
        buttons.addWidget(self.save)
        layout.addLayout(buttons)

        self.name.textChanged.connect(self._update)
        self.swatches.buttonClicked.connect(self._color_chosen)
        self.save.clicked.connect(self._save)
        self.apply_colors()
        self._update()

    def color_names(self) -> dict[str, str]:
        return {
            "amber": self.tr("Amber"),
            "teal": self.tr("Teal"),
            "blue": self.tr("Blue"),
            "violet": self.tr("Violet"),
            "rose": self.tr("Rose"),
            "green": self.tr("Green"),
        }

    def buttons(self) -> Sequence[QPushButton]:
        return [b for b in self.swatches.buttons() if isinstance(b, QPushButton)]

    def apply_colors(self) -> None:
        """Paint the swatches and the preview with the active theme's colors."""
        for swatch in self.buttons():
            background, _ = avatar_colors(str(swatch.property("avatar_color")))
            ring = COLORS["text"] if swatch.isChecked() else COLORS["border"]
            swatch.setStyleSheet(
                f"background: {background}; border: 2px solid {ring}; border-radius: 15px;"
                " padding: 0;"
            )
        self.preview.setStyleSheet(avatar_style(self.color, 56) + " font-size: 16pt;")

    def _color_chosen(self, button: QPushButton) -> None:
        self.color = str(button.property("avatar_color"))
        self.apply_colors()

    def _update(self) -> None:
        name = self.name.text().strip()
        self.preview.setText(initials(name or self.identity.display_name))
        self.heading.setText(name or self.identity.display_name)
        self.save.setEnabled(bool(name))
        self.status.hide()

    def _save(self) -> None:
        name = " ".join(self.name.text().split())
        if not name:
            self.status.setText(self.tr("Enter a display name."))
            self.status.show()
            return
        self.saved.emit(name, self.color)
        self.accept()
