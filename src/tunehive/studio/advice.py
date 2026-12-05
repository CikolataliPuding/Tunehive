"""Shows advice from the rule-based advisors (:mod:`tunehive.core.advice`) inline."""

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from tunehive.core.advice import Advice, AdviceAction
from tunehive.studio import text
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import dot, label


def advice_message(advice: Advice) -> str:
    """The advice in the UI language, with numbers in the UI locale."""
    params = {name: _local(value) for name, value in advice.params.items()}
    return text.error_message(advice.key, params)


def advice_color(advice: Advice) -> str:
    return COLORS["warning"] if advice.severity == "warning" else COLORS["info"]


def _local(value: str | int | float) -> str:
    if isinstance(value, int):
        return text.integer(value)
    if isinstance(value, float):
        return QLocale().toString(value, "g", 6)
    return value


class AdviceList(QWidget):
    """A colored line per piece of advice, with a button for each change it suggests."""

    action_requested = Signal(object)
    """The :class:`~tunehive.core.advice.AdviceAction` the user chose."""

    def __init__(self, rerun: bool = False, parent: QWidget | None = None) -> None:
        """``rerun``: actions start a new run (a finished run's view), not edit settings."""
        super().__init__(parent)
        self.rerun = rerun
        self.shown: tuple[list[Advice], bool] = ([], False)
        self.rows = QVBoxLayout(self)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setSpacing(6)
        self.hide()

    def set_advice(self, advice: list[Advice], actions: bool = True) -> None:
        if (advice, actions) == self.shown:
            return
        self.shown = (list(advice), actions)
        while self.rows.count():
            item = self.rows.takeAt(0)
            if item is not None and (widget := item.widget()) is not None:
                widget.deleteLater()
        for one in advice:
            self.rows.addWidget(self._row(one, actions))
        self.setVisible(bool(advice))

    def apply_colors(self) -> None:
        advice, actions = self.shown
        self.shown = ([], False)
        self.set_advice(advice, actions)

    def _row(self, advice: Advice, actions: bool) -> QWidget:
        row = QWidget()
        layout = QVBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        message = label(dot(advice_color(advice), advice_message(advice)), "Secondary", True, True)
        layout.addWidget(message)
        if actions and advice.actions:
            buttons = QHBoxLayout()
            buttons.setContentsMargins(14, 0, 0, 0)
            for action in advice.actions:
                button = QPushButton(self.action_label(action))
                button.setObjectName("LinkButton")
                button.clicked.connect(lambda _=False, a=action: self.action_requested.emit(a))
                buttons.addWidget(button, 0, Qt.AlignmentFlag.AlignLeft)
            buttons.addStretch(1)
            layout.addLayout(buttons)
        return row

    def action_label(self, action: AdviceAction) -> str:
        value = _local(action.value) if not isinstance(action.value, bool) else ""
        if self.rerun and action.kind == "set_epochs":
            return self.tr("Run again with %1 epochs").replace("%1", value)
        labels = {
            "set_method": self.tr("Use QLoRA"),
            "set_epochs": self.tr("Use %1 epochs"),
            "set_learning_rate": self.tr("Use learning rate %1"),
            "set_lora_rank": self.tr("Use LoRA rank %1"),
            "set_batch_size": self.tr("Use batch size %1"),
            "set_max_length": self.tr("Use max length %1"),
            "enable_checkpointing": self.tr("Turn on gradient checkpointing"),
        }
        return labels[action.kind].replace("%1", value)
