"""The two workflow screens: Prepare (data, documents, model, settings) and Results
(training, evaluation, export, publish). Each is a row of tabs over the existing pages,
so the sidebar has two entries instead of seven."""

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

DONE_MARK = "  ✓"


class Screen(QWidget):
    """Tabs over pages. ``tab_selected`` fires when the user clicks a tab."""

    tab_selected = Signal(str)

    def __init__(
        self, tabs: Sequence[tuple[str, str, QWidget]], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        row_holder = QWidget()
        row_holder.setObjectName("TabRow")
        row_holder.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row = QHBoxLayout(row_holder)
        row.setContentsMargins(20, 6, 20, 0)
        row.setSpacing(2)
        self.stack = QStackedWidget()
        self.buttons: dict[str, QPushButton] = {}
        self.pages: dict[str, QWidget] = {}
        self._titles: dict[str, str] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for key, title, page in tabs:
            button = QPushButton(title)
            button.setObjectName("TabButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _=False, k=key: self.tab_selected.emit(k))
            group.addButton(button)
            row.addWidget(button)
            self.buttons[key] = button
            self.pages[key] = page
            self._titles[key] = title
            self.stack.addWidget(page)
        row.addStretch(1)
        layout.addWidget(row_holder)
        layout.addWidget(self.stack, 1)
        self.show_tab(tabs[0][0])

    def show_tab(self, key: str) -> None:
        self.buttons[key].setChecked(True)
        self.stack.setCurrentWidget(self.pages[key])

    def current_tab(self) -> str:
        current = self.stack.currentWidget()
        return next(key for key, page in self.pages.items() if page is current)

    def set_done(self, key: str, done: bool) -> None:
        """Mark a tab as done (a check mark after its title)."""
        self.buttons[key].setText(self._titles[key] + (DONE_MARK if done else ""))
