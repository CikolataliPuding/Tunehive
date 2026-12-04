"""Small building blocks shared by Studio's pages."""

import html

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from tunehive.studio.theme import STATUS_COLORS


def label(
    text: str = "", object_name: str = "", word_wrap: bool = False, rich: bool = False
) -> QLabel:
    """A label that shows its text as typed. QLabel's default reads anything that looks
    like HTML as HTML, so names, answers or server messages with "<" could change what
    is shown (or load images); ``rich`` is only for markup Studio builds itself."""
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
    if object_name:
        widget.setObjectName(object_name)
    widget.setWordWrap(word_wrap)
    return widget


def colored(color: str, message: str) -> str:
    """``message`` in a color, as markup for a rich label; the message is escaped."""
    return f'<span style="color:{color}">{html.escape(message)}</span>'


def dot(color: str, message: str) -> str:
    """A colored dot before ``message``, as markup for a rich label; escaped."""
    return f'<span style="color:{color}">●</span> {html.escape(message)}'


def set_rich(widget: QLabel, markup: str) -> None:
    """Show markup built with :func:`colored` or :func:`dot`."""
    widget.setTextFormat(Qt.TextFormat.RichText)
    widget.setText(markup)


class Card(QFrame):
    """A card with a hairline border. Add children to ``card.body``."""

    def __init__(self, parent: QWidget | None = None, padding: int = 16) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(padding, padding - 2, padding, padding - 2)
        self.body.setSpacing(6)


class InfoCard(Card):
    """A small label / value / detail card, like the ones above the training view."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent, padding=14)
        self.title = label(title, "CardLabel")
        self.value = label("—", "CardValue")
        self.detail = label("", "Secondary")
        self.value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        for widget in (self.title, self.value, self.detail):
            self.body.addWidget(widget)

    def set(self, value: str, detail: str = "") -> None:
        self.value.setText(value)
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))


class Badge(QLabel):
    """A colored pill for a run status (finished, running, failed, ...)."""

    def __init__(self, text: str, status: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("Badge")
        foreground, background = STATUS_COLORS.get(status, STATUS_COLORS["unknown"])
        self.setStyleSheet(f"color: {foreground}; background: {background};")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # The stylesheet's padding is applied after layout measures the label, so reserve
        # room for it here (the app font is larger than the badge font: a safe estimate).
        self.setMinimumWidth(self.fontMetrics().horizontalAdvance(text) + 20)


class EmptyState(QWidget):
    """A centered invitation shown when a list or page has nothing yet."""

    def __init__(self, title: str, body: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(6)
        self.title = label(title, "EmptyTitle")
        self.body = label(body, "Secondary", word_wrap=True)
        for widget in (self.title, self.body):
            widget.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(widget)
