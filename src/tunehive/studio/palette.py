"""The command palette (Ctrl+K): type a few letters of what you want to do, press Enter.

Commands are plain data (a title, an optional shortcut, an action); the main window
builds the list each time the palette opens, so it only offers what can be done now."""

import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QKeyEvent, QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tunehive.studio.widgets import label


@dataclass(frozen=True)
class Command:
    title: str
    action: Callable[[], None]
    shortcut: str = ""
    """A QKeySequence string such as ``"Ctrl+N"``; shown next to the title."""
    group: str = ""
    """A short word shown before the title, such as the section it opens."""


def fold(value: str) -> str:
    """Compare without case or accents, so "egitim" finds "Eğitim"."""
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c)).replace("ı", "i")


def matches(query: str, command: Command) -> bool:
    """Every word of the query appears in the title or group, in any order."""
    haystack = fold(f"{command.group} {command.title}")
    return all(word in haystack for word in fold(query).split())


def _rank(query: str, command: Command) -> int:
    """0: the title starts with the query; 1: the title has every word; 2: only with
    the group's name (so "run" lists the run commands after the ones titled "run")."""
    title = fold(command.title)
    if title.startswith(query):
        return 0
    return 1 if all(word in title for word in query.split()) else 2


def filter_commands(query: str, commands: Sequence[Command]) -> list[Command]:
    """Matching commands, best matches first."""
    found = [c for c in commands if matches(query, c)]
    folded = fold(query).strip()
    return sorted(found, key=lambda c: _rank(folded, c)) if folded else found


class CommandPalette(QDialog):
    def __init__(self, commands: Sequence[Command], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.commands = list(commands)
        self.chosen: Command | None = None
        self.setWindowTitle(self.tr("Commands"))
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        self.setObjectName("Palette")
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        self.search = QLineEdit()
        self.search.setPlaceholderText(self.tr("Type a command, e.g. new run, try, compare…"))
        layout.addWidget(self.search)
        self.list = QListWidget()
        self.list.setMinimumHeight(320)
        layout.addWidget(self.list)
        layout.addWidget(
            label(self.tr("Enter runs the command · Esc closes · Ctrl+K opens this"), "Secondary")
        )
        self.search.textChanged.connect(self._fill)
        self.search.installEventFilter(self)
        self.list.itemActivated.connect(lambda _item: self.run_selected())
        self._fill("")

    def _fill(self, query: str) -> None:
        self.list.clear()
        for command in filter_commands(query, self.commands):
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, command)
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(8, 4, 8, 4)
            layout.setSpacing(10)
            if command.group:
                layout.addWidget(label(command.group, "Muted"))
            layout.addWidget(label(command.title))
            layout.addStretch(1)
            if command.shortcut:
                keys = QKeySequence(command.shortcut).toString(
                    QKeySequence.SequenceFormat.PortableText
                )
                layout.addWidget(label(keys, "Secondary"))
            item.setSizeHint(row.sizeHint())
            self.list.addItem(item)
            self.list.setItemWidget(item, row)
        if self.list.count():
            self.list.setCurrentRow(0)

    def visible_titles(self) -> list[str]:
        return [
            self.list.item(i).data(Qt.ItemDataRole.UserRole).title for i in range(self.list.count())
        ]

    def run_selected(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        self.chosen = item.data(Qt.ItemDataRole.UserRole)
        self.accept()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 (Qt)
        """Arrow keys move through the list while typing; Enter runs the command."""
        if watched is self.search and isinstance(event, QKeyEvent):
            if event.type() != QEvent.Type.KeyPress:
                return False
            key = event.key()
            if key in (Qt.Key.Key_Down, Qt.Key.Key_Up):
                step = 1 if key == Qt.Key.Key_Down else -1
                row = self.list.currentRow() + step
                if 0 <= row < self.list.count():
                    self.list.setCurrentRow(row)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.run_selected()
                return True
        return super().eventFilter(watched, event)


def run_palette(commands: Sequence[Command], parent: QWidget) -> None:
    """Show the palette; run the chosen command after it has closed."""
    palette = CommandPalette(commands, parent)
    if palette.exec() and palette.chosen is not None:
        palette.chosen.action()
