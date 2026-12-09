"""Small building blocks shared by Studio's pages."""

import html

from PySide6.QtCore import QMargins, QPoint, QRect, QSize, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QFrame, QLabel, QLayout, QLayoutItem, QVBoxLayout, QWidget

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


SCREEN_SHARE = 0.92
"""The most of the screen's free area a window or dialog takes when it opens."""


def fit_to_screen(widget: QWidget, width: int, height: int) -> None:
    """Resize ``widget`` to ``width`` x ``height``, or less where the screen is smaller.

    Sizes are in logical pixels, so with Windows display scaling at 125% a 1920 x 1080
    screen has only 1536 x 816 of them free: a fixed 820 high window would put its
    bottom buttons off the screen.
    """
    parent = widget.parentWidget()
    screen = (parent.screen() if parent is not None else None) or QGuiApplication.primaryScreen()
    if screen is not None:
        free = screen.availableGeometry()
        width = min(width, int(free.width() * SCREEN_SHARE))
        height = min(height, int(free.height() * SCREEN_SHARE))
    widget.resize(width, height)


class FlowLayout(QLayout):
    """Lays its widgets out in a row and wraps them onto the next line when the row is
    too narrow, so a row of buttons never sets a page's minimum width (translations
    make button texts longer)."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 8) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._spacing = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802 (Qt naming)
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802 (Qt naming)
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802 (Qt naming)
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802 (Qt naming)
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 (Qt naming)
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 (Qt naming)
        return self._arrange(QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 (Qt naming)
        super().setGeometry(rect)
        self._arrange(rect, move=True)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt naming)
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802 (Qt naming)
        """As wide as the widest widget: the rest wraps."""
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins: QMargins = self.contentsMargins()
        return size + QSize(margins.left() + margins.right(), margins.top() + margins.bottom())

    def _arrange(self, rect: QRect, *, move: bool) -> int:
        margins = self.contentsMargins()
        area = rect.marginsRemoved(margins)
        x, y, line_height = area.x(), area.y(), 0
        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            hint = item.sizeHint()
            if x > area.x() and x + hint.width() > area.right() + 1:
                x, y = area.x(), y + line_height + self._spacing
                line_height = 0
            if move:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._spacing
            line_height = max(line_height, hint.height())
        return y + line_height - rect.y() + margins.bottom()
